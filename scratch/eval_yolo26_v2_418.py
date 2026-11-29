# -*- coding: utf-8 -*-
"""Evaluate YOLO26m (best.pt and best.onnx) on the full Benchmark v2 (418 images / 552 GT boxes)
using the EXACT same dual-preresize (conf=0.30) and one-to-one matching protocol as YOLOv10b
in run_benchmark_v2_418.py.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.modules["pyarrow"] = None  # Avoid Windows pyarrow DLL issue
import av  # noqa: F401
from PIL import Image, ImageOps

PROJECT_ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(PROJECT_ROOT))

from class_names import class_names
from eval_segmentation_benchmark import match_boxes_one_to_one
from ultralytics import YOLO
from utils import predict_with_dual_preresize

VERIFIED_MAPPING_PATH = PROJECT_ROOT / "scratch" / "gt_mapping_v2_verified.json"
CACHE_DIR = PROJECT_ROOT / "scratch" / "bench_cache_v2"
OUT_JSON = CACHE_DIR / "yolo26_v2_418_eval.json"


def _norm_cls(s: str) -> str:
    return s.split("(")[0].strip().lower().replace(" ", "")


def load_v2_targets():
    mp = json.loads(VERIFIED_MAPPING_PATH.read_text(encoding="utf-8"))
    inst_by_file = defaultdict(list)
    for inst in mp["instances"]:
        inst_by_file[inst["file_name"]].append(inst)
    return sorted(inst_by_file.keys()), inst_by_file


def eval_model(label: str, weights_path: Path, target_files, inst_by_file, full_to_short):
    print(f"\n=== Evaluating {label}: {weights_path.name} on {len(target_files)} images ===", flush=True)
    model = YOLO(str(weights_path), task="detect")
    if str(weights_path).endswith(".pt"):
        model.overrides["device"] = "cpu"

    th1 = th2 = fn_tot = fp_tot = tot_preds = tot_gts = zero_box = 0
    times_ms = []
    t_start = time.perf_counter()

    for idx, fn in enumerate(target_files):
        insts = inst_by_file[fn]
        img_path = insts[0]["image_path"]
        pil_upright = ImageOps.exif_transpose(Image.open(img_path))

        t0 = time.perf_counter()
        res = predict_with_dual_preresize(model, pil_upright, conf=0.30)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)

        preds = []
        for b in res.boxes:
            cid = int(b.cls[0].item())
            if cid < 0 or cid >= len(class_names):
                continue
            full_name = class_names[cid]["name"]
            if full_name == "Con nguoi (Human)":
                continue
            conf_val = float(b.conf[0].item())
            xyxy = b.xyxy[0].cpu().numpy().tolist()
            preds.append({
                "bbox_xyxy": [round(float(v), 2) for v in xyxy[:4]],
                "class_id": cid,
                "class_name": full_name,
                "short_class": _norm_cls(full_to_short.get(full_name, full_name)),
                "confidence": round(conf_val, 4),
            })

        if len(preds) == 0:
            zero_box += 1
        tot_preds += len(preds)
        tot_gts += len(insts)
        insts_norm = [{**g, "short_class": _norm_cls(g["short_class"])} for g in insts]
        awr_m, rem_p1, rem_g1 = match_boxes_one_to_one(preds, insts_norm, iou_thr=0.5, require_same_class=True)
        rem_preds = [preds[i] for i in rem_p1]
        rem_gts = [insts_norm[j] for j in rem_g1]
        sub_agn, rem_p2, rem_g2 = match_boxes_one_to_one(rem_preds, rem_gts, iou_thr=0.5, require_same_class=False)

        th1 += len(awr_m)
        th2 += len(sub_agn)
        fn_tot += len(rem_g2)
        fp_tot += len(rem_p2)

        if (idx + 1) % 60 == 0 or (idx + 1) == len(target_files):
            elapsed = time.perf_counter() - t_start
            loc_rec = (th1 + th2) / max(1, tot_gts) * 100.0
            print(
                f"  [{idx+1}/{len(target_files)}] elapsed={elapsed:.1f}s | "
                f"LocRec={loc_rec:.1f}% | TH1={th1} TH2={th2} FN={fn_tot} FP={fp_tot} 0-box={zero_box}",
                flush=True,
            )

    loc_rec = (th1 + th2) / max(1, tot_gts) * 100.0
    loc_prec = (th1 + th2) / max(1, tot_preds) * 100.0
    cls_rec = th1 / max(1, tot_gts) * 100.0
    cls_prec = th1 / max(1, tot_preds) * 100.0
    mean_ms = sum(times_ms) / max(1, len(times_ms))
    summary = {
        "label": label,
        "weights": str(weights_path),
        "n_images": len(target_files),
        "total_gts": tot_gts,
        "total_preds": tot_preds,
        "th1": th1,
        "th2": th2,
        "fn": fn_tot,
        "fp": fp_tot,
        "zero_box_images": zero_box,
        "loc_recall_pct": round(loc_rec, 2),
        "loc_precision_pct": round(loc_prec, 2),
        "class_recall_pct": round(cls_rec, 2),
        "class_precision_pct": round(cls_prec, 2),
        "mean_detect_ms": round(mean_ms, 1),
    }
    print(f"RESULT [{label}]: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main():
    target_files, inst_by_file = load_v2_targets()
    full_to_short = {}
    for item in class_names:
        fn_cls = item["name"] if isinstance(item, dict) else str(item)
        full_to_short[fn_cls] = fn_cls.split(" (")[0]

    results = {}
    pt_path = PROJECT_ROOT / "model" / "yolov26" / "best.pt"
    onnx_path = PROJECT_ROOT / "model" / "yolov26" / "best.onnx"

    if pt_path.exists():
        results["yolo26m_pt"] = eval_model("YOLO26m (.pt, dual)", pt_path, target_files, inst_by_file, full_to_short)
    if onnx_path.exists():
        try:
            results["yolo26m_onnx"] = eval_model("YOLO26m (ONNX, dual)", onnx_path, target_files, inst_by_file, full_to_short)
        except Exception as e:
            print(f"[WARN] ONNX eval failed: {e}", flush=True)
            results["yolo26m_onnx_error"] = str(e)

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved complete YOLO26m v2 benchmark to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
