"""
Zero-Leakage Detection Ensemble Probe B: YOLOv10b + YOLO26m (ONNX) on Benchmark v2 (418 images / 552 GT).
Both models were trained strictly on VietFood67 (zero exposure to Benchmark v2).

Step 1: Cache per-image YOLO26m ONNX detections (dual-preresize, conf=0.30) to
        scratch/bench_cache_v2/yolo26_onnx_detections.json (resumable).
Step 2: Evaluate zero-parameter / standard fusion strategies against YOLOv10b & YOLO26m baselines:
        - Baseline A: YOLOv10b alone
        - Baseline B: YOLO26m ONNX alone
        - Fusion 1 (Class Override): YOLOv10b boxes; if YOLO26m overlaps IoU>=0.5, use YOLO26m class
        - Fusion 2 (Class Override + Add High-Conf YOLO26m >=0.50): fixes both TH2 and FN
        - Fusion 3 (Class Override + Add All YOLO26m >=0.30): max recall
        - Fusion 4 (Max-Conf Class + Add High-Conf YOLO26m >=0.50)
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.modules["pyarrow"] = None
import av  # noqa: F401
from PIL import Image, ImageOps

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

from class_names import class_names
from eval_segmentation_benchmark import match_boxes_one_to_one
from ultralytics import YOLO
from utils import predict_with_dual_preresize

MP_V2 = ROOT / "scratch" / "gt_mapping_v2_verified.json"
CACHE_DIR = ROOT / "scratch" / "bench_cache_v2"
V10_CACHE = CACHE_DIR / "yolo_detections.json"
V26_CACHE = CACHE_DIR / "yolo26_onnx_detections.json"
V26_ONNX = ROOT / "model" / "yolov26" / "best.onnx"


def norm_cls(s: str) -> str:
    return s.split("(")[0].strip().lower().replace(" ", "")


def box_iou(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def ensure_v26_cache(inst_by_file, full_to_short):
    if V26_CACHE.exists():
        data = json.loads(V26_CACHE.read_text(encoding="utf-8"))
        if len(data) >= len(inst_by_file):
            print(f"[Cache] Loaded {len(data)} YOLO26m ONNX detections from {V26_CACHE.name}")
            return data
    else:
        data = {}

    print(f"[Run] Caching YOLO26m ONNX detections on {len(inst_by_file)} images...", flush=True)
    model = YOLO(str(V26_ONNX), task="detect")
    t0_all = time.perf_counter()
    files = sorted(inst_by_file.keys())
    for idx, fn in enumerate(files):
        if fn in data:
            continue
        img_path = inst_by_file[fn][0]["image_path"]
        pil_img = ImageOps.exif_transpose(Image.open(img_path))
        t0 = time.perf_counter()
        res = predict_with_dual_preresize(model, pil_img, conf=0.30)[0]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        preds = []
        for b in res.boxes:
            cid = int(b.cls[0].item())
            if cid < 0 or cid >= len(class_names):
                continue
            full_name = class_names[cid]["name"]
            if full_name == "Con nguoi (Human)":
                continue
            xyxy = b.xyxy[0].cpu().numpy().tolist()
            preds.append(
                {
                    "bbox_xyxy": [round(float(v), 2) for v in xyxy[:4]],
                    "class_id": cid,
                    "class_name": full_name,
                    "short_class": norm_cls(full_to_short.get(full_name, full_name)),
                    "confidence": round(float(b.conf[0].item()), 4),
                }
            )
        data[fn] = {"preds": preds, "detect_ms": round(dt_ms, 2)}
        if (idx + 1) % 50 == 0 or (idx + 1) == len(files):
            V26_CACHE.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            el = time.perf_counter() - t0_all
            print(f"  [{idx+1:3d}/{len(files)}] elapsed {el:.1f}s ({el/(idx+1):.2f}s/img)", flush=True)
    return data


def fuse_boxes(v10_preds, v26_preds, mode: str):
    if mode == "v10":
        return v10_preds
    if mode == "v26":
        return v26_preds

    # Match v10 and v26 greedily by IoU >= 0.50
    pairs = []
    for i, a in enumerate(v10_preds):
        for j, b in enumerate(v26_preds):
            iou = box_iou(a["bbox_xyxy"], b["bbox_xyxy"])
            if iou >= 0.50:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_i, used_j = set(), set()
    match_j_for_i = {}
    for iou, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            match_j_for_i[i] = j

    out = []
    for i, a in enumerate(v10_preds):
        item = dict(a)
        if i in match_j_for_i:
            b = v26_preds[match_j_for_i[i]]
            if mode.startswith("v26_cls"):
                item["class_id"] = b["class_id"]
                item["class_name"] = b["class_name"]
                item["short_class"] = b["short_class"]
            elif mode.startswith("maxconf_cls"):
                if b["confidence"] > a["confidence"]:
                    item["class_id"] = b["class_id"]
                    item["class_name"] = b["class_name"]
                    item["short_class"] = b["short_class"]
        out.append(item)

    if mode.endswith("add50"):
        for j, b in enumerate(v26_preds):
            if j not in used_j and b["confidence"] >= 0.50:
                out.append(dict(b))
    elif mode.endswith("add30"):
        for j, b in enumerate(v26_preds):
            if j not in used_j and b["confidence"] >= 0.30:
                out.append(dict(b))
    return out


def eval_mode(label, mode, v10_data, v26_data, inst_by_file):
    th1 = th2 = fn = fp = zero_box = tot_gt = tot_pred = 0
    for fn_name, insts in sorted(inst_by_file.items()):
        p10 = [{**p, "short_class": norm_cls(p["short_class"])} for p in v10_data[fn_name]["preds"]]
        p26 = [{**p, "short_class": norm_cls(p["short_class"])} for p in v26_data[fn_name]["preds"]]
        fused = fuse_boxes(p10, p26, mode)
        if len(fused) == 0:
            zero_box += 1
        tot_pred += len(fused)
        tot_gt += len(insts)
        g_norm = [{**g, "short_class": norm_cls(g["short_class"])} for g in insts]
        awr, rp1, rg1 = match_boxes_one_to_one(fused, g_norm, iou_thr=0.5, require_same_class=True)
        sub, rp2, rg2 = match_boxes_one_to_one(
            [fused[i] for i in rp1], [g_norm[j] for j in rg1], iou_thr=0.5, require_same_class=False
        )
        th1 += len(awr)
        th2 += len(sub)
        fn += len(rg2)
        fp += len(rp2)

    loc_rec = (th1 + th2) / tot_gt * 100.0
    cls_rec = th1 / tot_gt * 100.0
    loc_prec = (th1 + th2) / max(1, tot_pred) * 100.0
    cls_prec = th1 / max(1, tot_pred) * 100.0
    print(
        f"{label:42s} | LocRec={loc_rec:5.2f}% ClsRec={cls_rec:5.2f}% LocPrec={loc_prec:5.2f}% ClsPrec={cls_prec:5.2f}% | "
        f"TH1={th1:3d} TH2={th2:3d} FN={fn:3d} FP={fp:2d} 0box={zero_box:3d}"
    )


def main():
    mp = json.loads(MP_V2.read_text(encoding="utf-8"))
    inst_by_file = defaultdict(list)
    full_to_short = {}
    for x in mp["instances"]:
        inst_by_file[x["file_name"]].append(x)
        full_to_short[x["vietfood67_class_name"]] = x["short_class"]

    v10_data = json.loads(V10_CACHE.read_text(encoding="utf-8"))
    v26_data = ensure_v26_cache(inst_by_file, full_to_short)

    print("\n=== ZERO-LEAKAGE DETECTION ENSEMBLE COMPARISON (418 images / 552 GT) ===")
    eval_mode("1. YOLOv10b alone (baseline)", "v10", v10_data, v26_data, inst_by_file)
    eval_mode("2. YOLO26m ONNX alone (baseline)", "v26", v10_data, v26_data, inst_by_file)
    eval_mode("3. Fusion: v10 boxes + v26 class override", "v26_cls", v10_data, v26_data, inst_by_file)
    eval_mode("4. Fusion: v26 cls + add v26 (>=0.50)", "v26_cls_add50", v10_data, v26_data, inst_by_file)
    eval_mode("5. Fusion: v26 cls + add v26 (>=0.30)", "v26_cls_add30", v10_data, v26_data, inst_by_file)
    eval_mode("6. Fusion: maxconf cls + add v26 (>=0.50)", "maxconf_cls_add50", v10_data, v26_data, inst_by_file)
    eval_mode("7. Fusion: maxconf cls + add v26 (>=0.30)", "maxconf_cls_add30", v10_data, v26_data, inst_by_file)


if __name__ == "__main__":
    main()
