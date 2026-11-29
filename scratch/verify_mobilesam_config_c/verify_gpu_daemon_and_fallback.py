"""GPU end-to-end verification for restarted volume_worker.py --daemon + emergency fallback propagation.

1. Spawns a fresh volume_worker.py --daemon on real CUDA (GTX 1650), sends the 3 aspect-ratio
   real images (20:9 portrait, 20:9 landscape, 4:3) prepared in verification_results.json,
   verifies MobileSAMSegmenter loaded on device=cuda, 0 emergency fallbacks, valid overlays.
2. Runs an end-to-end process_job emergency-fallback propagation check on real image
   (simulating model_unavailable) verifying seg_emergency_fallback_count,
   seg_emergency_fallback_reasons, and estimation warnings are surfaced in the worker payload.

Saves output to scratch/verify_mobilesam_config_c/gpu_daemon_and_fallback.json.
"""

import base64
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "scratch" / "verify_mobilesam_config_c"
VERIF_JSON = OUT_DIR / "verification_results.json"
OUT_JSON = OUT_DIR / "gpu_daemon_and_fallback.json"


def load_prepared_jobs():
    with open(VERIF_JSON, "r", encoding="utf-8") as f:
        prev = json.load(f)
    # Reconstruct the 3 real jobs from saved vol_src_*.jpg + previous detections via coordinate_flow_spy
    #Wait: coordinate_flow_spy didn't save raw bboxes; let's extract them cleanly once from saved images via ONNX/GT?
    # Better: use verified GT bboxes for the exact 3 images so zero YOLO/Streamlit import needed!
    gt_path = ROOT / "scratch" / "gt_mapping_v2_verified.json"
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    by_name = {}
    for inst in gt["instances"]:
        fn = inst["file_name"]
        by_name.setdefault(fn, []).append(inst)

    mapping = {
        "portrait_20_9": ("Pho1 (1).jpg", OUT_DIR / "vol_src_portrait_20_9.jpg", [900, 2000]),
        "landscape_20_9": ("BanhCuon2 (3).jpg", OUT_DIR / "vol_src_landscape_20_9.jpg", [2000, 900]),
        "ratio_4_3": ("Banh beo 1.jpg", OUT_DIR / "vol_src_ratio_4_3.jpg", [1500, 2000]),
    }
    jobs = {}
    for key, (fname, jpg_path, expected_vol) in mapping.items():
        assert jpg_path.is_file(), f"Missing {jpg_path}"
        insts = by_name[fname]
        w_orig, h_orig = int(insts[0]["width"]), int(insts[0]["height"])
        vol_w, vol_h = expected_vol
        sx, sy = float(vol_w) / float(w_orig), float(vol_h) / float(h_orig)
        dets = []
        for ins in insts:
            bx = ins.get("bbox_xyxy") or ins.get("bbox")
            x1 = max(0, min(vol_w, int(round(float(bx[0]) * sx))))
            y1 = max(0, min(vol_h, int(round(float(bx[1]) * sy))))
            x2 = max(0, min(vol_w, int(round(float(bx[2]) * sx))))
            y2 = max(0, min(vol_h, int(round(float(bx[3]) * sy))))
            dets.append({
                "bbox": [x1, y1, x2, y2],
                "class_name": ins["vietfood67_class_name"],
                "confidence": 0.95,
            })
        jobs[key] = {
            "file_name": fname,
            "vol_jpg": str(jpg_path),
            "vol_size": expected_vol,
            "detections": dets,
        }
    return jobs


def run_gpu_daemon_smoke(jobs: dict) -> dict:
    cmd = [sys.executable, str(ROOT / "volume_worker.py"), "--daemon"]
    stderr_log_path = OUT_DIR / "daemon_gpu_stderr.log"
    stderr_fh = open(stderr_log_path, "w", encoding="utf-8")
    env = os.environ.copy()
    env.pop("CUDA_VISIBLE_DEVICES", None)  # ensure real GPU visibility

    t_boot = time.perf_counter()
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
        ready_msg = None
        while True:
            line = proc.stdout.readline()
            if not line:
                stderr_fh.flush()
                raise AssertionError(
                    "GPU daemon exited before ready:\n"
                    + stderr_log_path.read_text(encoding="utf-8", errors="replace")
                )
            line = line.strip()
            if line.startswith("{"):
                ready_msg = json.loads(line)
                break
        boot_s = round(time.perf_counter() - t_boot, 2)
        assert ready_msg.get("status") == "ready", f"Unexpected ready: {ready_msg}"

        results = {}
        for idx, (key, info) in enumerate(jobs.items()):
            req = {
                "image_path": info["vol_jpg"],
                "detections": info["detections"],
            }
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
                    raise AssertionError(
                        f"GPU daemon closed stdout on {key}:\n"
                        + stderr_log_path.read_text(encoding="utf-8", errors="replace")
                    )
                line = line.strip()
                if line.startswith("{"):
                    resp_line = line
                    break
            dt_ms = (time.perf_counter() - t0) * 1000.0
            payload = json.loads(resp_line)
            assert "error" not in payload, f"GPU daemon error on {key}: {payload['error']}"
            assert payload["seg_backend_used"] == "MobileSAMSegmenter"
            assert payload["seg_emergency_fallback_count"] == 0, (
                f"Unexpected emergency fallback on GPU daemon {key}: {payload['seg_emergency_fallback_reasons']}"
            )
            ov_bytes = base64.b64decode(payload["visualizations"]["mask_overlay"])
            ov_im = Image.open(io.BytesIO(ov_bytes))
            ow, oh = ov_im.size
            assert [ow, oh] == info["vol_size"], f"Overlay {[ow, oh]} != {info['vol_size']}"

            results[key] = {
                "file_name": info["file_name"],
                "explicit_backend_arg": req.get("backend", "<default>"),
                "worker_mode": payload.get("worker_mode"),
                "worker_pid": payload.get("worker_pid"),
                "worker_elapsed_s": payload.get("worker_elapsed_s"),
                "roundtrip_ms": round(dt_ms, 1),
                "seg_backend_used": payload["seg_backend_used"],
                "seg_emergency_fallback_count": payload["seg_emergency_fallback_count"],
                "seg_emergency_fallback_reasons": payload["seg_emergency_fallback_reasons"],
                "overlay_size": [ow, oh],
                "scale_source": payload["scale"]["scale_source"],
                "mm_per_pixel": round(float(payload["scale"]["mm_per_pixel"]), 5),
                "estimations": [
                    {
                        "class_name": e["class_name"],
                        "volume_cm3": round(float(e["volume_cm3"]), 2),
                        "mass_g": round(float(e["mass_g"]), 2),
                    }
                    for e in payload["estimations"]
                ],
            }

        proc.stdin.close()
        proc.wait(timeout=15)
        stderr_fh.flush()
        stderr_text = stderr_log_path.read_text(encoding="utf-8", errors="replace")
        loaded_mobilesam_cuda = "MobileSAM loaded successfully" in stderr_text and "device=cuda" in stderr_text
        loaded_depth_cuda = "Depth Anything V2 loaded" in stderr_text and "device=cuda" in stderr_text
        no_640_seg = "segmentation on 640x640" not in stderr_text

        assert loaded_mobilesam_cuda, "Daemon did NOT load MobileSAM on CUDA! Check daemon_gpu_stderr.log"
        assert no_640_seg, "Daemon erroneously ran 640x640 segmentation!"

        return {
            "pass": True,
            "daemon_pid": ready_msg.get("pid"),
            "daemon_boot_s": boot_s,
            "loaded_mobilesam_cuda": loaded_mobilesam_cuda,
            "loaded_depth_cuda": loaded_depth_cuda,
            "no_640x640_resize": no_640_seg,
            "stderr_log": str(stderr_log_path),
            "jobs": results,
        }
    finally:
        if proc.poll() is None:
            proc.kill()
        stderr_fh.close()


def run_e2e_emergency_fallback_propagation(jobs: dict) -> dict:
    """Verify emergency fallback count, reasons, and warnings propagate end-to-end through volume_worker.process_job."""
    import torch  # noqa: F401
    from food_volume_pipeline import FoodVolumePipeline
    import volume_worker

    pipe = FoodVolumePipeline()
    seg = pipe.segmenter
    # Simulate unavailable MobileSAM model cleanly (without deleting checkpoint)
    seg._available = False
    seg._predictor = None
    seg._load_model = lambda: None

    info = jobs["portrait_20_9"]
    job = {
        "image_path": info["vol_jpg"],
        "detections": info["detections"],
        "backend": "mobilesam",
    }
    payload = volume_worker.process_job(job, pipe)
    expected_n = len(info["detections"])
    assert payload["seg_backend_used"] == "MobileSAMSegmenter"
    assert payload["seg_emergency_fallback_count"] == expected_n, (
        f"Expected {expected_n}, got {payload['seg_emergency_fallback_count']}"
    )
    assert len(payload["seg_emergency_fallback_reasons"]) == expected_n
    assert all(r.endswith(":model_unavailable") for r in payload["seg_emergency_fallback_reasons"])
    # Check per-estimation warning also surfaced (not silent!)
    est_warnings = [w for e in payload["estimations"] for w in e.get("warnings", [])]
    assert any("MobileSAM emergency fallback (model_unavailable)" in w for w in est_warnings), (
        f"Emergency fallback warning missing from estimation warnings: {est_warnings}"
    )

    return {
        "pass": True,
        "tested_image": info["file_name"],
        "seg_backend_used": payload["seg_backend_used"],
        "seg_emergency_fallback_count": payload["seg_emergency_fallback_count"],
        "seg_emergency_fallback_reasons": payload["seg_emergency_fallback_reasons"],
        "estimation_warnings": est_warnings,
        "estimations_returned": len(payload["estimations"]),
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    jobs = load_prepared_jobs()
    print("[1/2] Running live restarted volume_worker.py --daemon smoke test on GTX 1650 (CUDA)...", flush=True)
    gpu_daemon_res = run_gpu_daemon_smoke(jobs)
    print(f"  PASS: GPU daemon PID={gpu_daemon_res['daemon_pid']} booted in {gpu_daemon_res['daemon_boot_s']}s, MobileSAM=cuda, 0 fallbacks.", flush=True)

    print("[2/2] Running end-to-end emergency fallback propagation test through volume_worker.process_job...", flush=True)
    fb_res = run_e2e_emergency_fallback_propagation(jobs)
    print(f"  PASS: fallback surfaced cleanly (count={fb_res['seg_emergency_fallback_count']}, reasons={fb_res['seg_emergency_fallback_reasons']}).", flush=True)

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu_daemon_smoke": gpu_daemon_res,
        "e2e_emergency_fallback_propagation": fb_res,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL GPU DAEMON & FALLBACK CHECKS PASSED -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
