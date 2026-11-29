"""Comprehensive verification suite for MobileSAM Config C production deployment.

Saves full structured results to scratch/verify_mobilesam_config_c/verification_results.json
and smoke test overlay images to scratch/verify_mobilesam_config_c/smoke_overlays/.

Does NOT modify scratch/bench_cache_v2/, checkpoints/, or frozen reports in results/.
"""

import base64
import hashlib
import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import av  # noqa: F401  (must precede ultralytics/cv2/utils, matching regression_coordinate_flow.py)
import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ultralytics import YOLO
from class_names import class_names
from utils import predict_with_dual_preresize

OUT_DIR = ROOT / "scratch" / "verify_mobilesam_config_c"
OVERLAY_DIR = OUT_DIR / "smoke_overlays"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)


def pick_3_aspect_images() -> Dict[str, dict]:
    """Select 3 real images (20:9 portrait, 20:9 landscape, 4:3) from verified GT mapping."""
    gt_path = ROOT / "scratch" / "gt_mapping_v2_verified.json"
    with open(gt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    images = data.get("instances", data.get("images", data)) if isinstance(data, dict) else data

    picked: Dict[str, dict] = {}
    seen = set()
    for entry in images:
        p = entry.get("image_path") or entry.get("path")
        if not p or p in seen or not os.path.isfile(p):
            continue
        seen.add(p)
        with Image.open(p) as im:
            im_t = ImageOps.exif_transpose(im)
            w, h = im_t.size
        ratio = max(w, h) / float(min(w, h))
        if "portrait_20_9" not in picked and h > w and 2.1 <= ratio <= 2.35:
            picked["portrait_20_9"] = {"path": p, "orig_size": [w, h], "ratio": round(w / h, 4)}
        elif "landscape_20_9" not in picked and w > h and 2.1 <= ratio <= 2.35:
            picked["landscape_20_9"] = {"path": p, "orig_size": [w, h], "ratio": round(w / h, 4)}
        elif "ratio_4_3" not in picked and 1.25 <= ratio <= 1.40:
            picked["ratio_4_3"] = {"path": p, "orig_size": [w, h], "ratio": round(w / h, 4)}
        if len(picked) == 3:
            break
    assert len(picked) == 3, f"Could not find all 3 aspect ratios, found: {list(picked.keys())}"
    return picked


def run_contract_and_unit_tests() -> dict:
    """Verify Config C contract and all emergency-fallback edge cases."""
    import pipeline_config
    from food_segmentation import MobileSAMSegmenter
    from food_volume_pipeline import FoodVolumePipeline

    src = inspect.getsource(MobileSAMSegmenter.segment)
    assert MobileSAMSegmenter.prefers_full_res is True, "prefers_full_res must be True"
    assert pipeline_config.SEGMENTATION_BACKEND == "mobilesam"
    assert pipeline_config.MOBILESAM_ENABLE_CANDIDATE_FILTER is True
    assert pipeline_config.MOBILESAM_ENABLE_EROSION is False
    assert "fallback_fg" not in src, "Found residual fallback_fg OR logic in MobileSAMSegmenter.segment"
    assert "mask |" not in src, "Found residual mask | OR logic in MobileSAMSegmenter.segment"

    pipe = FoodVolumePipeline()
    assert type(pipe.segmenter).__name__ == "MobileSAMSegmenter", (
        f"Expected MobileSAMSegmenter, got {type(pipe.segmenter).__name__}"
    )

    h, w = 240, 320
    img_rgb = np.full((h, w, 3), 180, dtype=np.uint8)
    # Draw distinct colored foreground patch inside bbox for GrabCut sanity
    img_rgb[60:180, 80:240] = (200, 80, 60)
    det = [{"bbox": (60, 40, 260, 200), "class_name": "TestDish", "confidence": 0.9}]
    # bbox_area = 200 * 160 = 32000

    class _DummyModel:
        mask_threshold = 0.0

    class _MockPredictor:
        def __init__(self, mode: str):
            self.mode = mode
            self.model = _DummyModel()
            self.im = None
            self.features = None
            self.batch = None

        def reset_image(self):
            pass

        def preprocess(self, imgs):
            return torch.zeros((1, 3, h, w), dtype=torch.float32)

        def get_im_features(self, im_t):
            if self.mode == "encode_exception":
                raise RuntimeError("simulated_encode_fail")
            return torch.zeros((1, 1), dtype=torch.float32)

        def prompt_inference(self, im, bboxes, multimask_output=True):
            if self.mode == "predict_exception":
                raise RuntimeError("simulated_predict_fail")
            if self.mode == "small_valid":
                # 3 small valid masks: 10%, 5%, 8% of bbox (all < 2/3)
                # Expected Config C behavior: pick largest (10%), NO GrabCut fallback!
                logits = torch.full((3, h, w), -5.0, dtype=torch.float32)
                logits[0, 80:120, 100:180] = 5.0   # 40*80 = 3200 (10%)
                logits[1, 80:100, 100:180] = 5.0   # 20*80 = 1600 (5%)
                logits[2, 80:112, 100:180] = 5.0   # 32*80 = 2560 (8%)
                return logits, torch.tensor([0.7, 0.9, 0.8])
            if self.mode == "candidate_filter_ge_2_3":
                # 3 candidates: 30% (<2/3), 75% (>=2/3), 95% (>=2/3)
                # Expected: pick smallest >=2/3 -> 75%
                logits = torch.full((3, h, w), -5.0, dtype=torch.float32)
                logits[0, 40:136, 60:160] = 5.0    # 96*100 = 9600 (30%)
                logits[1, 40:160, 60:260] = 5.0    # 120*200 = 24000 (75%)
                logits[2, 40:192, 60:260] = 5.0    # 152*200 = 30400 (95%)
                return logits, torch.tensor([0.95, 0.85, 0.80])
            if self.mode == "empty_mask":
                logits = torch.full((3, h, w), -5.0, dtype=torch.float32)
                return logits, torch.tensor([0.1, 0.1, 0.1])
            if self.mode == "zero_candidates":
                logits = torch.zeros((0, h, w), dtype=torch.float32)
                return logits, torch.zeros((0,), dtype=torch.float32)
            raise ValueError(self.mode)

    def _make_seg(mode: str) -> MobileSAMSegmenter:
        seg = MobileSAMSegmenter(device="cpu")
        if mode == "unavailable":
            seg._predictor = None
            seg._available = False
            seg._load_model = lambda: None
        else:
            seg._predictor = _MockPredictor(mode)
            seg._available = True
            seg._load_model = lambda: None
        return seg

    cases = {}

    # 1. Valid small mask (< 2/3) must be preserved verbatim with 0 emergency fallbacks
    seg = _make_seg("small_valid")
    res = seg.segment(img_rgb, det)
    expected_small = np.zeros((h, w), dtype=bool)
    expected_small[80:120, 100:180] = True
    assert np.array_equal(res[0].mask, expected_small), "Valid small mask was altered!"
    assert seg.last_emergency_fallback_count == 0
    assert seg.last_emergency_fallback_reasons == []
    cases["valid_small_mask_below_2_3"] = {
        "pass": True,
        "mask_pixels": int(res[0].mask.sum()),
        "ratio_to_bbox": round(float(res[0].mask.sum()) / 32000.0, 4),
        "emergency_fallback_count": seg.last_emergency_fallback_count,
    }

    # 2. Candidate filter (>= 2/3) picks smallest valid candidate (75% over 95%)
    seg = _make_seg("candidate_filter_ge_2_3")
    res = seg.segment(img_rgb, det)
    expected_75 = np.zeros((h, w), dtype=bool)
    expected_75[40:160, 60:260] = True
    assert np.array_equal(res[0].mask, expected_75), "Candidate filter did not pick smallest >=2/3!"
    assert seg.last_emergency_fallback_count == 0
    cases["candidate_filter_ge_2_3"] = {
        "pass": True,
        "mask_pixels": int(res[0].mask.sum()),
        "emergency_fallback_count": seg.last_emergency_fallback_count,
    }

    # 3. Empty mask -> emergency fallback
    seg = _make_seg("empty_mask")
    res = seg.segment(img_rgb, det)
    assert res[0].mask.shape == (h, w) and res[0].mask.dtype == bool and res[0].mask.any()
    assert seg.last_emergency_fallback_count == 1
    assert seg.last_emergency_fallback_reasons == ["TestDish:empty_or_invalid_mask"]
    cases["empty_mask_emergency_fallback"] = {
        "pass": True,
        "mask_pixels": int(res[0].mask.sum()),
        "emergency_fallback_count": seg.last_emergency_fallback_count,
        "reasons": list(seg.last_emergency_fallback_reasons),
    }

    # 4. Zero candidates / invalid shape -> emergency fallback
    seg = _make_seg("zero_candidates")
    res = seg.segment(img_rgb, det)
    assert res[0].mask.shape == (h, w) and res[0].mask.any()
    assert seg.last_emergency_fallback_count == 1
    assert seg.last_emergency_fallback_reasons == ["TestDish:empty_or_invalid_mask"]
    cases["zero_candidates_emergency_fallback"] = {
        "pass": True,
        "emergency_fallback_count": seg.last_emergency_fallback_count,
        "reasons": list(seg.last_emergency_fallback_reasons),
    }

    # 5. Predict exception -> emergency fallback
    seg = _make_seg("predict_exception")
    res = seg.segment(img_rgb, det)
    assert res[0].mask.shape == (h, w) and res[0].mask.any()
    assert seg.last_emergency_fallback_count == 1
    assert seg.last_emergency_fallback_reasons == ["TestDish:prediction_exception:RuntimeError"]
    cases["predict_exception_emergency_fallback"] = {
        "pass": True,
        "emergency_fallback_count": seg.last_emergency_fallback_count,
        "reasons": list(seg.last_emergency_fallback_reasons),
    }

    # 6. Encode exception -> emergency fallback
    seg = _make_seg("encode_exception")
    res = seg.segment(img_rgb, det)
    assert res[0].mask.shape == (h, w) and res[0].mask.any()
    assert seg.last_emergency_fallback_count == 1
    assert seg.last_emergency_fallback_reasons == ["TestDish:encode_exception:RuntimeError"]
    cases["encode_exception_emergency_fallback"] = {
        "pass": True,
        "emergency_fallback_count": seg.last_emergency_fallback_count,
        "reasons": list(seg.last_emergency_fallback_reasons),
    }

    # 7. Unavailable model -> emergency fallback
    seg = _make_seg("unavailable")
    res = seg.segment(img_rgb, det)
    assert res[0].mask.shape == (h, w) and res[0].mask.any()
    assert seg.last_emergency_fallback_count == 1
    assert seg.last_emergency_fallback_reasons == ["TestDish:model_unavailable"]
    cases["model_unavailable_emergency_fallback"] = {
        "pass": True,
        "emergency_fallback_count": seg.last_emergency_fallback_count,
        "reasons": list(seg.last_emergency_fallback_reasons),
    }

    return {
        "prefers_full_res": MobileSAMSegmenter.prefers_full_res,
        "default_backend": pipeline_config.SEGMENTATION_BACKEND,
        "enable_candidate_filter": pipeline_config.MOBILESAM_ENABLE_CANDIDATE_FILTER,
        "enable_erosion": pipeline_config.MOBILESAM_ENABLE_EROSION,
        "no_grabcut_or_in_source": True,
        "cases": cases,
    }


def prepare_yolo_inputs(picked: Dict[str, dict]) -> Dict[str, dict]:
    """Run real YOLO + dual-preresize on the 3 images (exact Streamlit flow)."""
    model = YOLO(str(ROOT / "model" / "yolov10" / "YOLOv10b_VietFood67_SGD_new_bigger.pt"))
    model.overrides["device"] = "cpu"
    prepared = {}
    for key, meta in picked.items():
        with Image.open(meta["path"]) as im:
            uploaded_image = ImageOps.exif_transpose(im).convert("RGB")
        w_orig, h_orig = uploaded_image.size
        volume_source_image = uploaded_image.copy()
        volume_source_image.thumbnail((2000, 2000))
        vol_w, vol_h = volume_source_image.size
        sx = float(vol_w) / float(w_orig)
        sy = float(vol_h) / float(h_orig)

        results = predict_with_dual_preresize(model, uploaded_image, conf=0.35)
        r = results[0]
        dets = []
        for box in r.boxes:
            xyxy = box.xyxy.cpu().numpy()[0] if hasattr(box.xyxy, "cpu") else np.asarray(box.xyxy)[0]
            cid = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            cname = class_names[cid]["name"]
            x1 = max(0, min(vol_w, int(round(float(xyxy[0]) * sx))))
            y1 = max(0, min(vol_h, int(round(float(xyxy[1]) * sy))))
            x2 = max(0, min(vol_w, int(round(float(xyxy[2]) * sx))))
            y2 = max(0, min(vol_h, int(round(float(xyxy[3]) * sy))))
            if x2 > x1 and y2 > y1:
                dets.append({"bbox": [x1, y1, x2, y2], "class_name": cname, "confidence": conf})

        tmp_jpg = OUT_DIR / f"vol_src_{key}.jpg"
        volume_source_image.save(tmp_jpg, format="JPEG", quality=92)
        prepared[key] = {
            **meta,
            "orig_size": [w_orig, h_orig],
            "vol_size": [vol_w, vol_h],
            "vol_ratio": round(vol_w / vol_h, 4),
            "vol_jpg": str(tmp_jpg),
            "detections": dets,
        }
        assert len(dets) > 0, f"No YOLO detections found for {key} ({meta['path']})"
    return prepared


def run_coordinate_flow_spy(prepared: Dict[str, dict]) -> dict:
    """Verify exact image size, aspect ratio, bbox, and mask shape inside MobileSAMSegmenter.segment()."""
    from food_volume_pipeline import FoodVolumePipeline
    from food_segmentation import MobileSAMSegmenter
    import volume_worker

    pipe = FoodVolumePipeline()
    seg = pipe.segmenter
    assert isinstance(seg, MobileSAMSegmenter)

    orig_segment = seg.segment
    spy_records = []

    def spied_segment(image_rgb, detections, raw_only=False):
        out = orig_segment(image_rgb, detections, raw_only=raw_only)
        spy_records.append({
            "input_shape": list(image_rgb.shape),
            "input_bboxes": [list(d["bbox"]) for d in detections],
            "output_mask_shapes": [list(r.mask.shape) for r in out],
            "output_bboxes": [list(r.bbox) for r in out],
            "mask_pixels": [int(r.mask.sum()) for r in out],
            "mask_in_bbox_pixels": [
                int(r.mask[r.bbox[1]:r.bbox[3], r.bbox[0]:r.bbox[2]].sum())
                for r in out
            ],
            "emergency_fallback_count": int(seg.last_emergency_fallback_count),
            "emergency_fallback_reasons": list(seg.last_emergency_fallback_reasons),
        })
        return out

    seg.segment = spied_segment

    summary = {}
    for key, info in prepared.items():
        spy_records.clear()
        job = {
            "image_path": info["vol_jpg"],
            "detections": info["detections"],
            "backend": "mobilesam",
        }
        payload = volume_worker.process_job(job, pipe)
        assert len(spy_records) == 1
        rec = spy_records[0]
        vol_w, vol_h = info["vol_size"]
        in_h, in_w, in_c = rec["input_shape"]

        assert (in_w, in_h, in_c) == (vol_w, vol_h, 3), (
            f"{key}: MobileSAM received {rec['input_shape']} instead of ({vol_h}, {vol_w}, 3)"
        )
        assert (in_w, in_h) != (640, 640), f"{key}: MobileSAM erroneously received 640x640!"
        assert abs((in_w / in_h) - (vol_w / vol_h)) < 1e-6
        expected_bboxes = [list(d["bbox"]) for d in info["detections"]]
        assert rec["input_bboxes"] == expected_bboxes, f"{key}: bbox mismatch into MobileSAM!"
        assert rec["output_bboxes"] == expected_bboxes, f"{key}: bbox mismatch out of MobileSAM!"
        for mshape, mpix, in_box in zip(
            rec["output_mask_shapes"], rec["mask_pixels"], rec["mask_in_bbox_pixels"]
        ):
            assert mshape == [vol_h, vol_w], f"{key}: mask shape {mshape} != {[vol_h, vol_w]}"
            assert mpix > 0, f"{key}: empty mask!"
            assert in_box / float(mpix) > 0.70, (
                f"{key}: mask appears misaligned with bbox ({in_box}/{mpix})"
            )

        summary[key] = {
            "orig_size": info["orig_size"],
            "vol_size": info["vol_size"],
            "mobilesam_input_shape": rec["input_shape"],
            "aspect_ratio_match": True,
            "bbox_exact_match": True,
            "mask_shape_match": True,
            "num_detections": len(expected_bboxes),
            "mask_pixels": rec["mask_pixels"],
            "mask_in_bbox_ratios": [
                round(ib / float(mp), 4)
                for ib, mp in zip(rec["mask_in_bbox_pixels"], rec["mask_pixels"])
            ],
            "emergency_fallback_count": rec["emergency_fallback_count"],
            "seg_backend_used": payload["seg_backend_used"],
            "estimations": [
                {
                    "class_name": e["class_name"],
                    "volume_cm3": round(float(e["volume_cm3"]), 2),
                    "mass_g": round(float(e["mass_g"]), 2),
                }
                for e in payload["estimations"]
            ],
        }
    return summary


def run_restarted_daemon_smoke_test(prepared: Dict[str, dict]) -> dict:
    """Spawn a fresh volume_worker.py --daemon and verify live responses for all 3 aspects."""
    env = os.environ.copy()
    cmd = [sys.executable, str(ROOT / "volume_worker.py"), "--daemon"]
    stderr_log_path = OUT_DIR / "daemon_stderr.log"
    stderr_fh = open(stderr_log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr_fh,
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        # Skip any non-JSON stdout noise before the ready handshake
        ready_msg = None
        while True:
            ready_line = proc.stdout.readline()
            if not ready_line:
                stderr_fh.flush()
                err = stderr_log_path.read_text(encoding="utf-8", errors="replace")
                raise AssertionError(f"Daemon exited before ready handshake. stderr:\n{err}")
            ready_line = ready_line.strip()
            if ready_line.startswith("{"):
                ready_msg = json.loads(ready_line)
                break
        assert ready_msg.get("status") == "ready", f"Unexpected ready message: {ready_msg}"

        daemon_results = {}
        for idx, (key, info) in enumerate(prepared.items()):
            req = {
                "image_path": info["vol_jpg"],
                "detections": info["detections"],
            }
            # Image 0 tests implicit default (no backend key); images 1-2 pass "mobilesam"
            if idx > 0:
                req["backend"] = "mobilesam"
            t0 = time.perf_counter()
            proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()
            resp_line = ""
            while True:
                line = proc.stdout.readline()
                if not line:
                    stderr_fh.flush()
                    err = stderr_log_path.read_text(encoding="utf-8", errors="replace")
                    raise AssertionError(f"Daemon closed stdout on {key}. stderr:\n{err}")
                line = line.strip()
                if line.startswith("{"):
                    resp_line = line
                    break
            dt_ms = (time.perf_counter() - t0) * 1000.0
            payload = json.loads(resp_line)
            assert "error" not in payload, f"Daemon job failed on {key}: {payload['error']}"
            assert payload["seg_backend_used"] == "MobileSAMSegmenter", (
                f"Expected MobileSAMSegmenter, got {payload['seg_backend_used']}"
            )
            assert payload["seg_emergency_fallback_count"] == 0, (
                f"Unexpected emergency fallback on {key}: {payload['seg_emergency_fallback_reasons']}"
            )

            # Decode and verify overlay dimensions
            overlay_bytes = base64.b64decode(payload["visualizations"]["mask_overlay"])
            overlay_im = Image.open(io.BytesIO(overlay_bytes))
            ow, oh = overlay_im.size
            vol_w, vol_h = info["vol_size"]
            assert (ow, oh) == (vol_w, vol_h), f"Overlay size {(ow, oh)} != {(vol_w, vol_h)}"
            out_overlay_path = OVERLAY_DIR / f"daemon_overlay_{key}.jpg"
            overlay_im.save(out_overlay_path, format="JPEG", quality=92)

            daemon_results[key] = {
                "explicit_backend_arg": req.get("backend", "<default>"),
                "worker_mode": payload.get("worker_mode"),
                "worker_pid": payload.get("worker_pid"),
                "seg_backend_used": payload["seg_backend_used"],
                "seg_emergency_fallback_count": payload["seg_emergency_fallback_count"],
                "seg_emergency_fallback_reasons": payload["seg_emergency_fallback_reasons"],
                "overlay_size": [ow, oh],
                "vol_size": [vol_w, vol_h],
                "scale_source": payload["scale"]["scale_source"],
                "mm_per_pixel": round(float(payload["scale"]["mm_per_pixel"]), 5),
                "num_estimations": len(payload["estimations"]),
                "estimations": [
                    {
                        "class_name": e["class_name"],
                        "mass_g": round(float(e["mass_g"]), 2),
                        "volume_cm3": round(float(e["volume_cm3"]), 2),
                    }
                    for e in payload["estimations"]
                ],
                "roundtrip_ms": round(dt_ms, 1),
                "overlay_saved": str(out_overlay_path),
            }

        proc.stdin.close()
        proc.wait(timeout=15)
        return {
            "daemon_ready": True,
            "daemon_pid": ready_msg.get("pid"),
            "stderr_log": str(stderr_log_path),
            "jobs": daemon_results,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
        stderr_fh.close()


def check_frozen_artifacts() -> dict:
    """Record size, mtime, and SHA256 of frozen caches, reports, and checkpoints."""
    targets = [
        ROOT / "scratch" / "bench_cache_v2" / "segmentation_3models_418.json",
        ROOT / "scratch" / "bench_cache_v2" / "mobilesam_meta.json",
        ROOT / "results" / "segmentation_3models_418_report.md",
        ROOT / "results" / "benchmark_v2_418_report.md",
        ROOT / "checkpoints" / "mobile_sam.pt",
    ]
    out = {}
    for p in targets:
        if not p.exists():
            out[str(p.relative_to(ROOT))] = {"exists": False}
            continue
        st = p.stat()
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        out[str(p.relative_to(ROOT))] = {
            "exists": True,
            "size_bytes": st.st_size,
            "mtime_iso": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
            "sha256": h.hexdigest(),
        }
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t_start = time.perf_counter()
    print("[1/4] Running Config C contract & emergency-fallback unit tests...")
    unit_res = run_contract_and_unit_tests()
    print("  PASS: all 7 unit/edge-case tests passed.")

    print("[2/4] Picking 3 real images (20:9 portrait, 20:9 landscape, 4:3) and running YOLO...")
    picked = pick_3_aspect_images()
    prepared = prepare_yolo_inputs(picked)
    for k, v in prepared.items():
        print(f"  {k}: orig={v['orig_size']} -> vol={v['vol_size']} ({len(v['detections'])} dets) [{Path(v['path']).name}]")

    print("[3/4] Running coordinate-flow spy on process_job -> MobileSAMSegmenter.segment()...")
    coord_res = run_coordinate_flow_spy(prepared)
    print("  PASS: MobileSAM input shape, aspect ratio, bbox, and mask shape match volume_source_image on all 3 aspects.")

    print("[4/4] Running live restarted volume_worker.py --daemon smoke test...")
    daemon_res = run_restarted_daemon_smoke_test(prepared)
    print("  PASS: restarted daemon runs MobileSAMSegmenter (0 emergency fallbacks) on all 3 aspects.")

    frozen_res = check_frozen_artifacts()
    full = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "unit_and_contract": unit_res,
        "coordinate_flow_spy": coord_res,
        "daemon_smoke_test": daemon_res,
        "frozen_artifacts_integrity": frozen_res,
    }
    out_json = OUT_DIR / "verification_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2, ensure_ascii=False)
    print(f"ALL VERIFICATION CHECKS PASSED -> {out_json}")


if __name__ == "__main__":
    main()
