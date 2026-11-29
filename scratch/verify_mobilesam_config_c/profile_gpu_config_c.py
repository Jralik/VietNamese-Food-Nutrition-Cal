"""Standalone GTX 1650 GPU profiling script for MobileSAM Config C (production).

Measures on real volume_source_image inputs (aspect-preserving, <=2000px long side):
  - Peak allocated VRAM (MiB)
  - Peak reserved VRAM (MiB)
  - P50, Mean, P95 latency (ms)
  - CPU RAM RSS (MiB)
  - OOM count
  - Comparison against frozen baseline (results/segmentation_3models_418_report.md)

Does NOT set arbitrary VRAM thresholds and does NOT overwrite frozen benchmarks.
Saves output to scratch/verify_mobilesam_config_c/gpu_profile_config_c.json.
"""

import gc
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT_JSON = ROOT / "scratch" / "verify_mobilesam_config_c" / "gpu_profile_config_c.json"

FROZEN_BASELINE = {
    "source": "results/segmentation_3models_418_report.md (MobileSAM Config C)",
    "peak_allocated_mib": 313.2,
    "p50_ms": 182.2,
    "mean_ms": 325.8,
    "p95_ms": 1028.3,
    "mean_cpu_ram_mib": 3302.2,
    "oom_count": 0,
}


def query_nvidia_smi() -> str:
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True, timeout=10)
        return out.strip()
    except Exception as e:
        return f"nvidia-smi error: {e}"


def select_stratified_samples(n_total: int = 20):
    """Select stratified real images across 20:9 portrait, 20:9 landscape, and 4:3."""
    gt_path = ROOT / "scratch" / "gt_mapping_v2_verified.json"
    with open(gt_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    images = data.get("instances", data.get("images", data)) if isinstance(data, dict) else data

    # Group verified GT bboxes per image_path (zero extra detector RAM overhead;
    # exact volume_source_image thumbnail <=2000px aspect-preserving scaling).
    by_path = {}
    for entry in images:
        p = entry.get("image_path") or entry.get("path")
        bbox = entry.get("bbox_xyxy") or entry.get("bbox")
        if not p or not bbox:
            continue
        by_path.setdefault(p, {"entry": entry, "bboxes": []})["bboxes"].append(
            {
                "bbox": bbox,
                "class_name": entry.get("vietfood67_class_name") or entry.get("short_class") or "Food",
                "confidence": 1.0,
            }
        )

    buckets = {"portrait_20_9": [], "landscape_20_9": [], "ratio_4_3": [], "other": []}
    for p, rec in by_path.items():
        if not os.path.isfile(p):
            continue
        entry = rec["entry"]
        w = int(entry.get("width") or 0)
        h = int(entry.get("height") or 0)
        if w <= 0 or h <= 0:
            with Image.open(p) as im:
                im_t = ImageOps.exif_transpose(im)
                w, h = im_t.size
        ratio = max(w, h) / float(min(w, h))
        item = {"path": p, "orig_size": [w, h], "gt_dets": rec["bboxes"]}
        if h > w and 2.1 <= ratio <= 2.35:
            buckets["portrait_20_9"].append(item)
        elif w > h and 2.1 <= ratio <= 2.35:
            buckets["landscape_20_9"].append(item)
        elif 1.25 <= ratio <= 1.40:
            buckets["ratio_4_3"].append(item)
        else:
            buckets["other"].append(item)
        if (
            len(buckets["portrait_20_9"]) >= 10
            and len(buckets["landscape_20_9"]) >= 10
            and len(buckets["ratio_4_3"]) >= 10
        ):
            break

    chosen = []
    # 2 warm-up + n_total timed samples
    need = n_total + 2
    order = ["portrait_20_9", "landscape_20_9", "ratio_4_3", "other"]
    idx = {k: 0 for k in order}
    while len(chosen) < need:
        progressed = False
        for k in order:
            if idx[k] < len(buckets[k]):
                chosen.append({**buckets[k][idx[k]], "bucket": k})
                idx[k] += 1
                progressed = True
                if len(chosen) >= need:
                    break
        if not progressed:
            break
    return chosen


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    smi_before = query_nvidia_smi()
    if not torch.cuda.is_available():
        report = {
            "status": "not_verified",
            "reason": "torch.cuda.is_available() is False",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "nvidia_smi_before": smi_before,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print("GPU profiling NOT verified: CUDA not available.")
        sys.exit(2)

    free_b, total_b = torch.cuda.mem_get_info()
    print(f"CUDA device: {torch.cuda.get_device_name(0)} | free={free_b/(1024**2):.1f} MiB / total={total_b/(1024**2):.1f} MiB")

    from food_segmentation import MobileSAMSegmenter

    print("Selecting stratified samples (2 warm-up + 20 timed across 20:9 portrait, 20:9 landscape, 4:3)...", flush=True)
    samples = select_stratified_samples(20)

    # Scale verified GT bboxes onto volume_source_image (aspect-preserving, <=2000px)
    prepared = []
    for s in samples:
        with Image.open(s["path"]) as im:
            uploaded_image = ImageOps.exif_transpose(im).convert("RGB")
        w_orig, h_orig = uploaded_image.size
        vol_im = uploaded_image.copy()
        vol_im.thumbnail((2000, 2000))
        vw, vh = vol_im.size
        sx, sy = float(vw) / float(w_orig), float(vh) / float(h_orig)
        dets = []
        for d in s["gt_dets"]:
            bx = d["bbox"]
            # gt_mapping_v2_verified stores [x1, y1, x2, y2] in upright image coords
            x1 = max(0, min(vw, int(round(float(bx[0]) * sx))))
            y1 = max(0, min(vh, int(round(float(bx[1]) * sy))))
            x2 = max(0, min(vw, int(round(float(bx[2]) * sx))))
            y2 = max(0, min(vh, int(round(float(bx[3]) * sy))))
            if x2 > x1 and y2 > y1:
                dets.append({"bbox": [x1, y1, x2, y2], "class_name": d["class_name"], "confidence": 1.0})
        if dets:
            prepared.append({
                "path": s["path"],
                "bucket": s["bucket"],
                "vol_size": [vw, vh],
                "img_rgb": np.asarray(vol_im),
                "dets": dets,
            })

    print(f"Prepared {len(prepared)} images with detections. Loading MobileSAM on CUDA...", flush=True)
    proc = psutil.Process(os.getpid())
    seg = MobileSAMSegmenter(device="cuda")
    oom_count = 0
    fallback_errors = []
    latencies_ms = []
    cpu_rams_mib = []
    per_image = []
    peak_alloc_mib = 0.0
    peak_res_mib = 0.0

    try:
        torch.cuda.reset_peak_memory_stats()
        seg._load_model()
        if not seg.is_available:
            raise RuntimeError("MobileSAM failed to load on CUDA")

        for i, item in enumerate(prepared):
            is_warmup = i < 2
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            try:
                res = seg.segment(item["img_rgb"], item["dets"])
                torch.cuda.synchronize()
            except torch.OutOfMemoryError as e:
                oom_count += 1
                print(f"OOM on image {i} ({Path(item['path']).name}): {e}", flush=True)
                torch.cuda.empty_cache()
                continue
            dt_ms = (time.perf_counter() - t0) * 1000.0
            alloc_mib = torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            res_mib = torch.cuda.max_memory_reserved() / (1024.0 ** 2)
            ram_mib = proc.memory_info().rss / (1024.0 ** 2)
            if seg.last_emergency_fallback_count > 0:
                fallback_errors.append({
                    "image": Path(item["path"]).name,
                    "reasons": list(seg.last_emergency_fallback_reasons),
                })
                if any("OutOfMemory" in r or "CUDA" in r or "RuntimeError" in r for r in seg.last_emergency_fallback_reasons):
                    oom_count += 1

            if not is_warmup:
                latencies_ms.append(dt_ms)
                cpu_rams_mib.append(ram_mib)
                peak_alloc_mib = max(peak_alloc_mib, alloc_mib)
                peak_res_mib = max(peak_res_mib, res_mib)
                per_image.append({
                    "image": Path(item["path"]).name,
                    "bucket": item["bucket"],
                    "vol_size": item["vol_size"],
                    "num_dets": len(item["dets"]),
                    "latency_ms": round(dt_ms, 2),
                    "peak_allocated_mib": round(alloc_mib, 2),
                    "peak_reserved_mib": round(res_mib, 2),
                    "emergency_fallback_count": int(seg.last_emergency_fallback_count),
                    "emergency_fallback_reasons": list(seg.last_emergency_fallback_reasons),
                })
        if fallback_errors:
            raise RuntimeError(
                f"CUDA inference fell back to emergency GrabCut on {len(fallback_errors)}/{len(prepared)} images "
                f"(first={fallback_errors[0]})"
            )
    except Exception as e:
        report = {
            "status": "not_verified",
            "reason": f"{type(e).__name__}: {e}",
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "free_vram_before_mib": round(free_b / (1024.0 ** 2), 1),
            "total_vram_mib": round(total_b / (1024.0 ** 2), 1),
            "oom_count": oom_count,
            "nvidia_smi_before": smi_before,
        }
        OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"GPU profiling FAILED ({type(e).__name__}: {e}) -> saved to {OUT_JSON}")
        sys.exit(1)
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not latencies_ms:
        print("No timed GPU runs completed.")
        sys.exit(1)

    p50 = float(np.percentile(latencies_ms, 50))
    mean_ms = float(np.mean(latencies_ms))
    p95 = float(np.percentile(latencies_ms, 95))
    mean_ram = float(np.mean(cpu_rams_mib))
    peak_ram = float(np.max(cpu_rams_mib))

    report = {
        "status": "verified",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu_name": torch.cuda.get_device_name(0),
        "free_vram_before_mib": round(free_b / (1024.0 ** 2), 1),
        "total_vram_mib": round(total_b / (1024.0 ** 2), 1),
        "num_warmup": 2,
        "num_timed_images": len(latencies_ms),
        "peak_allocated_mib": round(peak_alloc_mib, 2),
        "peak_reserved_mib": round(peak_res_mib, 2),
        "p50_ms": round(p50, 2),
        "mean_ms": round(mean_ms, 2),
        "p95_ms": round(p95, 2),
        "mean_cpu_ram_mib": round(mean_ram, 2),
        "peak_cpu_ram_mib": round(peak_ram, 2),
        "oom_count": oom_count,
        "frozen_baseline": FROZEN_BASELINE,
        "delta_vs_baseline": {
            "peak_allocated_mib": round(peak_alloc_mib - FROZEN_BASELINE["peak_allocated_mib"], 2),
            "p50_ms": round(p50 - FROZEN_BASELINE["p50_ms"], 2),
            "mean_ms": round(mean_ms - FROZEN_BASELINE["mean_ms"], 2),
            "p95_ms": round(p95 - FROZEN_BASELINE["p95_ms"], 2),
        },
        "per_image": per_image,
    }
    OUT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_image"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
