"""
Exact End-to-End Mass Evaluation of:
  1. Zero-Leakage Detection Ensemble (YOLOv10b + YOLO26m ONNX) on Benchmark v2 (418 imgs)
     AND Disjoint Split v2 \\ v1 (341 new imgs)
  2. Combined Ensemble + Multi-View Fusion (1-View vs 2-View vs 3-View vs All-View,
     strictly apples-to-apples session-balanced on N=76 meal servings with >=3 views)

Reuses cached MobileSAM Config C masks for all YOLOv10b boxes and runs MobileSAM Config C
on GPU ONLY for the small set of extra unmatched YOLO26m ONNX boxes (~20-30 boxes total).

Outputs:
  - scratch/bench_cache_v2/e2e_ensemble_multiview_results.json
"""
import gc
import itertools
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

from eval_segmentation_benchmark import match_boxes_one_to_one
from food_segmentation import MobileSAMSegmenter
from ultralytics.utils import ops
from volume_nutrition import VolumeNutritionEstimator

MP_V1 = ROOT / "scratch" / "gt_mapping_verified.json"
MP_V2 = ROOT / "scratch" / "gt_mapping_v2_verified.json"
CACHE_DIR = ROOT / "scratch" / "bench_cache_v2"
DEPTH_DIR = CACHE_DIR / "depth_ctx"
Z_MARKER_PATH = CACHE_DIR / "z_marker_cache.json"
V10_CACHE = CACHE_DIR / "yolo_detections.json"
V26_CACHE = CACHE_DIR / "yolo26_onnx_detections.json"
EXTRA_MASK_CACHE = CACHE_DIR / "yolo26_extra_mobilesam_c.npz"
OUT_JSON = CACHE_DIR / "e2e_ensemble_multiview_results.json"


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


def session_key(fname: str) -> str:
    stem = Path(fname).stem
    s = re.sub(r"(\s*\(\d+\))+$", "", stem).strip()
    s = re.sub(r"[\s_]+\d+$", "", s).strip()
    return s.lower()


def calc_stats(preds, gts):
    p = np.array(preds, dtype=float)
    g = np.array(gts, dtype=float)
    valid = g > 0
    p, g = p[valid], g[valid]
    ae = np.abs(p - g)
    ape = ae / g * 100.0
    r = float(np.corrcoef(p, g)[0, 1]) if len(p) > 2 else 0.0
    return {
        "n": int(len(p)),
        "mae": round(float(np.mean(ae)), 2),
        "rmse": round(float(np.sqrt(np.mean((p - g) ** 2))), 2),
        "mape": round(float(np.mean(ape)), 2),
        "med_ape": round(float(np.median(ape)), 2),
        "p90_ape": round(float(np.percentile(ape, 90)), 2),
        "mpe": round(float(np.mean((p - g) / g * 100.0)), 2),
        "r": round(r, 3),
    }


def match_v10_v26(p10, p26):
    pairs = []
    for i, a in enumerate(p10):
        for j, b in enumerate(p26):
            iou = box_iou(a["bbox_xyxy"], b["bbox_xyxy"])
            if iou >= 0.50:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    ui, uj = set(), set()
    match_j_for_i = {}
    for _, i, j in pairs:
        if i not in ui and j not in uj:
            ui.add(i)
            uj.add(j)
            match_j_for_i[i] = j
    unmatched_j = [j for j in range(len(p26)) if j not in uj]
    return match_j_for_i, unmatched_j


def compute_extra_masks(inst_by_file, v10_data, v26_data):
    """Run MobileSAM Config C ONLY on unmatched YOLO26m ONNX boxes (conf >= 0.30)."""
    needed = {}  # fn -> list of (j_idx, bbox_xyxy)
    for fn in sorted(inst_by_file.keys()):
        p10 = v10_data[fn]["preds"]
        p26 = v26_data[fn]["preds"]
        _, unmatched_j = match_v10_v26(p10, p26)
        extras = [(j, p26[j]["bbox_xyxy"]) for j in unmatched_j if p26[j]["confidence"] >= 0.30]
        if extras:
            needed[fn] = extras

    total_boxes = sum(len(v) for v in needed.values())
    print(f"[Extra MobileSAM C] Need masks for {total_boxes} extra YOLO26m boxes across {len(needed)} images", flush=True)

    # Check if already cached
    mask_dict = {}  # (fn, j) -> bool mask at (h_vol, w_vol)
    if EXTRA_MASK_CACHE.exists():
        z = np.load(EXTRA_MASK_CACHE)
        expected_keys = {f"{fn}__{j}" for fn, ex in needed.items() for j, _ in ex}
        if expected_keys.issubset(set(z.files)):
            for fn, ex in needed.items():
                for j, _ in ex:
                    mask_dict[(fn, j)] = z[f"{fn}__{j}"].astype(bool)
            z.close()
            print(f"[Extra MobileSAM C] Loaded {len(mask_dict)} cached masks from {EXTRA_MASK_CACHE.name}", flush=True)
            return mask_dict
        z.close()

    msam_seg = MobileSAMSegmenter()
    msam_seg._load_model()
    predictor = msam_seg._predictor
    t0 = time.perf_counter()

    save_payload = {}
    for idx, (fn, extras) in enumerate(sorted(needed.items())):
        img_path = inst_by_file[fn][0]["image_path"]
        pil_img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        image_rgb = np.array(pil_img)
        h_orig, w_orig = image_rgb.shape[:2]

        # Get target volume resolution (h_vol, w_vol) so cache stays tiny and exact
        stem = Path(fn).stem
        sc = np.load(DEPTH_DIR / f"scene_{stem}.npz", allow_pickle=True)
        h_vol, w_vol = int(sc["h_vol"]), int(sc["w_vol"])
        sc.close()

        predictor.reset_image()
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        predictor.batch = [["in_memory.jpg"], [image_bgr], None]
        with torch.inference_mode():
            im_tensor = predictor.preprocess([image_bgr])
            predictor.im = im_tensor
            predictor.features = predictor.get_im_features(im_tensor)

            for j, bbox in extras:
                x1, y1, x2, y2 = [float(v) for v in bbox]
                bbox_area = max(1.0, (x2 - x1) * (y2 - y1))
                pred_logits, pred_scores = predictor.prompt_inference(
                    predictor.im,
                    bboxes=[[x1, y1, x2, y2]],
                    multimask_output=True,
                )
                scaled_logits = ops.scale_masks(
                    pred_logits[None].float(), (h_orig, w_orig), padding=False
                )[0]
                cand_masks = (
                    (scaled_logits > predictor.model.mask_threshold)
                    .cpu()
                    .numpy()
                    .astype(bool)
                )
                cand_list = [cand_masks[k] for k in range(cand_masks.shape[0])]
                valid_cands = [m for m in cand_list if (m.sum() / bbox_area) >= msam_seg.min_mask_threshold]
                cand_full = (
                    min(valid_cands, key=lambda m: m.sum()).copy()
                    if valid_cands
                    else max(cand_list, key=lambda m: m.sum()).copy()
                )
                mv = cv2.resize(
                    cand_full.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
                mask_dict[(fn, j)] = mv
                save_payload[f"{fn}__{j}"] = mv

        predictor.reset_image()

    np.savez_compressed(EXTRA_MASK_CACHE, **save_payload)
    del predictor, msam_seg
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    print(f"[Extra MobileSAM C] Done {len(mask_dict)} masks in {time.perf_counter()-t0:.1f}s", flush=True)
    return mask_dict


def main():
    v1_mp = json.loads(MP_V1.read_text(encoding="utf-8"))
    v1_files = {x["file_name"] for x in v1_mp["instances"]}

    mp = json.loads(MP_V2.read_text(encoding="utf-8"))
    v10_data = json.loads(V10_CACHE.read_text(encoding="utf-8"))
    v26_data = json.loads(V26_CACHE.read_text(encoding="utf-8"))
    z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))

    inst_by_file = defaultdict(list)
    for x in mp["instances"]:
        inst_by_file[x["file_name"]].append(x)

    # Step 1: Segment ONLY the ~20-30 extra YOLO26m boxes with MobileSAM Config C
    extra_masks = compute_extra_masks(inst_by_file, v10_data, v26_data)

    # Step 2: Evaluate all modes across 418 images (full v2 & disjoint v2\v1 & multi-view sessions)
    vol_est = VolumeNutritionEstimator()

    MODES = [
        "oracle_ms_c",       # Reference 3D ceiling
        "e2e_v10",           # Current deployed baseline
        "e2e_cls_only",      # v10 boxes + maxconf class override with v26 (0 extra boxes)
        "e2e_ens_add50",     # maxconf class + add unmatched v26 >= 0.50
        "e2e_ens_add30",     # maxconf class + add unmatched v26 >= 0.30
    ]

    # Collect per-bucket (v2_all, v2_only_new) matched-group & full-meal predictions
    res_store = {
        b: {m: {"grp_p": [], "grp_g": [], "meal_p": [], "meal_g": []} for m in MODES}
        for b in ("v2_all", "v2_only_new")
    }
    meal_sessions = defaultdict(list)  # (skey, meal_gt) -> list of dicts with mode -> mass_g

    t_start = time.perf_counter()
    files = sorted(inst_by_file.keys())
    for idx, fn in enumerate(files):
        insts = inst_by_file[fn]
        stem = Path(fn).stem
        is_v1 = fn in v1_files
        buckets = ["v2_all"] if is_v1 else ["v2_all", "v2_only_new"]

        sc = np.load(DEPTH_DIR / f"scene_{stem}.npz", allow_pickle=True)
        depth_mm = sc["depth_mm"].astype(np.float32)
        K = sc["K"]
        mm_px = float(sc["mm_per_pixel"])
        scale_src = str(sc["scale_source"])
        d_anc = bool(sc["depth_anchored"])
        h_vol, w_vol = int(sc["h_vol"]), int(sc["w_vol"])
        sx, sy = float(sc["sx"]), float(sc["sy"])
        sc.close()

        ms_npz = np.load(CACHE_DIR / f"mobilesam_{stem}.npz")
        oracle_c = ms_npz["oracle_cand_raw"].astype(bool)
        yolo_c = ms_npz["yolo_cand_raw"].astype(bool)
        ms_npz.close()

        zm = z_marker_map.get(fn, {}).get("z_marker_depth_mm")
        parent = Path(insts[0]["image_path"]).parent.name
        skey = f"{parent}::{session_key(fn)}"

        # Pre-resize cached v10 masks once
        v10_masks_vol = []
        for pi in range(len(yolo_c)):
            m = yolo_c[pi]
            mv = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if m.shape[:2] != (h_vol, w_vol) else m
            v10_masks_vol.append(mv)

        # Ground-truth groups & Oracle MS-C
        gt_by_grp = {}
        oracle_by_grp = defaultdict(float)
        scene_cls = [x["vietfood67_class_name"] for x in insts]
        for gi, inst in enumerate(insts):
            gid = inst["short_class"]
            gw = inst.get("gt_weight_g")
            gt_by_grp[gid] = float(gw) if gw is not None else 0.0
            bx1, by1, bx2, by2 = inst["bbox_xyxy"]
            b_vol = (int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy)))
            m = oracle_c[gi]
            mv = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if m.shape[:2] != (h_vol, w_vol) else m
            pm = vol_est.estimate(
                depth_map_mm=depth_mm, food_mask=mv, class_name=inst["vietfood67_class_name"],
                mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
                K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls,
            ).mass_g
            oracle_by_grp[gid] += pm

        # Build detection lists + aligned masks for each E2E mode
        p10 = v10_data[fn]["preds"]
        p26 = v26_data[fn]["preds"]
        match_j_for_i, unmatched_j = match_v10_v26(p10, p26)

        mode_preds_masks = {}
        # 1) e2e_v10
        mode_preds_masks["e2e_v10"] = [(dict(p10[i]), v10_masks_vol[i]) for i in range(min(len(p10), len(v10_masks_vol)))]
        # 2) e2e_cls_only
        cls_only_list = []
        for i in range(min(len(p10), len(v10_masks_vol))):
            item = dict(p10[i])
            if i in match_j_for_i:
                b = p26[match_j_for_i[i]]
                if b["confidence"] > item["confidence"]:
                    item["class_id"] = b["class_id"]
                    item["class_name"] = b["class_name"]
                    item["short_class"] = b["short_class"]
            cls_only_list.append((item, v10_masks_vol[i]))
        mode_preds_masks["e2e_cls_only"] = cls_only_list
        # 3) e2e_ens_add50
        add50_list = list(cls_only_list)
        for j in unmatched_j:
            if p26[j]["confidence"] >= 0.50 and (fn, j) in extra_masks:
                add50_list.append((dict(p26[j]), extra_masks[(fn, j)]))
        mode_preds_masks["e2e_ens_add50"] = add50_list
        # 4) e2e_ens_add30
        add30_list = list(cls_only_list)
        for j in unmatched_j:
            if p26[j]["confidence"] >= 0.30 and (fn, j) in extra_masks:
                add30_list.append((dict(p26[j]), extra_masks[(fn, j)]))
        mode_preds_masks["e2e_ens_add30"] = add30_list

        # Cache (mask_id, class_name, scene_classes_tuple) volume estimates within this scene to avoid duplicate work!
        vol_memo = {}

        def est_cached(tag, mv, cname, bx, s_cls_tup):
            key = (tag, cname, s_cls_tup)
            if key not in vol_memo:
                bx1, by1, bx2, by2 = bx
                b_vol = (int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy)))
                vol_memo[key] = vol_est.estimate(
                    depth_map_mm=depth_mm, food_mask=mv, class_name=cname,
                    mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
                    K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=list(s_cls_tup),
                ).mass_g
            return vol_memo[key]

        has_full_meal = all(v > 0 for v in gt_by_grp.values()) and len(gt_by_grp) > 0
        meal_gt = sum(gt_by_grp.values()) if has_full_meal else 0.0
        session_entry = {"gt": meal_gt, "oracle_ms_c": sum(oracle_by_grp.values())}

        # Record Oracle MS-C
        for b in buckets:
            for gid, gm in gt_by_grp.items():
                if gm > 0:
                    res_store[b]["oracle_ms_c"]["grp_p"].append(oracle_by_grp[gid])
                    res_store[b]["oracle_ms_c"]["grp_g"].append(gm)
            if has_full_meal:
                res_store[b]["oracle_ms_c"]["meal_p"].append(sum(oracle_by_grp.values()))
                res_store[b]["oracle_ms_c"]["meal_g"].append(meal_gt)

        # Record each E2E mode
        g_norm = [{**g, "short_class": norm_cls(g["short_class"])} for g in insts]
        for mode_name, pm_list in mode_preds_masks.items():
            s_cls_tup = tuple(p["class_name"] for p, _ in pm_list)
            masses = []
            for k_i, (p, mv) in enumerate(pm_list):
                tag = f"{mode_name}_{k_i}" if k_i >= len(p10) else f"v10_{k_i}"
                masses.append(est_cached(tag, mv, p["class_name"], p["bbox_xyxy"], s_cls_tup))

            e2e_meal_total = sum(masses)
            session_entry[mode_name] = e2e_meal_total

            # Matched-group evaluation (exact same 1-to-1 box matching as run_v1b_v2_minus_v1_eval.py)
            p_norm = [{**p, "short_class": norm_cls(p["short_class"])} for p, _ in pm_list]
            awr, rp1, rg1 = match_boxes_one_to_one(p_norm, g_norm, iou_thr=0.5, require_same_class=True)
            sub, rp2, rg2 = match_boxes_one_to_one(
                [p_norm[i] for i in rp1], [g_norm[j] for j in rg1], iou_thr=0.5, require_same_class=False
            )
            pred_for_gt = {gi: pi for pi, gi, _ in awr}
            for spi, sgi, _ in sub:
                pred_for_gt[rg1[sgi]] = rp1[spi]

            grp_insts = defaultdict(list)
            for gi, inst in enumerate(insts):
                grp_insts[inst["short_class"]].append(gi)

            for b in buckets:
                for gid, g_indices in grp_insts.items():
                    gm = gt_by_grp[gid]
                    if gm <= 0:
                        continue
                    # Group is matched if every GT instance in the group has a matched pred
                    if all(gi in pred_for_gt for gi in g_indices):
                        pm_grp = sum(masses[pred_for_gt[gi]] for gi in g_indices)
                        res_store[b][mode_name]["grp_p"].append(pm_grp)
                        res_store[b][mode_name]["grp_g"].append(gm)
                if has_full_meal:
                    res_store[b][mode_name]["meal_p"].append(e2e_meal_total)
                    res_store[b][mode_name]["meal_g"].append(meal_gt)

        if has_full_meal:
            meal_sessions[(skey, round(meal_gt, 1))].append(session_entry)

        if (idx + 1) % 100 == 0 or (idx + 1) == len(files):
            print(f"  [{idx+1:3d}/{len(files)}] elapsed {time.perf_counter()-t_start:.1f}s", flush=True)

    gc.collect()

    # Summarize Single-View Results
    out = {"single_view": {}, "multi_view_session_balanced": {}}
    print("\n================ 1. SINGLE-VIEW E2E MASS EVALUATION ================")
    for b in ("v2_all", "v2_only_new"):
        out["single_view"][b] = {}
        print(f"\n--- Split: {b} ---")
        for m in MODES:
            gs = calc_stats(res_store[b][m]["grp_p"], res_store[b][m]["grp_g"])
            ms = calc_stats(res_store[b][m]["meal_p"], res_store[b][m]["meal_g"])
            out["single_view"][b][m] = {"matched_group": gs, "full_meal": ms}
            print(
                f"  {m:15s} | Group (N={gs['n']:3d}): MAE={gs['mae']:5.2f}g MAPE={gs['mape']:5.2f}% Med={gs['med_ape']:5.2f}% r={gs['r']:.3f} "
                f"| Full-Meal (N={ms['n']:3d}): MAE={ms['mae']:5.2f}g RMSE={ms['rmse']:6.2f}g MAPE={ms['mape']:5.2f}% Med={ms['med_ape']:5.2f}% P90={ms['p90_ape']:5.2f}% r={ms['r']:.3f}"
            )

    # Summarize Multi-View Session-Balanced Results (N=76 servings with >=3 views)
    mv3 = {k: v for k, v in meal_sessions.items() if len(v) >= 3}
    print(f"\n================ 2. COMBINED ENSEMBLE + MULTI-VIEW (N={len(mv3)} meals >=3 views, session-balanced) ================")
    for m in MODES:
        out["multi_view_session_balanced"][m] = {}
        print(f"\n--- Mode: {m} ---")
        for label, k_views, agg in [
            ("1-View", 1, "mean"),
            ("2-View Mean", 2, "mean"),
            ("3-View Median", 3, "median"),
            ("3-View Mean", 3, "mean"),
            ("All-View Median", 0, "median"),
            ("All-View Mean", 0, "mean"),
        ]:
            maes, mapes, rmses = [], [], []
            for _, views in mv3.items():
                gt = views[0]["gt"]
                vals = [v[m] for v in views]
                if k_views == 0:
                    ests = [float(np.median(vals) if agg == "median" else np.mean(vals))]
                else:
                    ests = [float(np.median(c) if agg == "median" else np.mean(c)) for c in itertools.combinations(vals, k_views)]
                maes.append(np.mean([abs(e - gt) for e in ests]))
                mapes.append(np.mean([abs(e - gt) / gt * 100.0 for e in ests]))
                rmses.append(np.mean([(e - gt) ** 2 for e in ests]))
            row = {
                "n_servings": len(mv3),
                "mae": round(float(np.mean(maes)), 2),
                "rmse": round(float(np.sqrt(np.mean(rmses))), 2),
                "mape": round(float(np.mean(mapes)), 2),
            }
            out["multi_view_session_balanced"][m][label] = row
            print(f"  {label:16s} | MAE={row['mae']:5.2f} g | RMSE={row['rmse']:6.2f} g | MAPE={row['mape']:5.2f}%")

    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
