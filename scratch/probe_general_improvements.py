"""
Zero-Parameter Generalizability Probe A: Multi-View Fusion (Mean / Median / 2-view / 3-view)
on Benchmark v2 multi-view sessions (same physical dish photographed from 2-9 angles).
Read-only over existing MobileSAM C + Depth + YOLO caches — zero parameter tuning!
"""
import gc
import itertools
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

from eval_segmentation_benchmark import match_boxes_one_to_one
from volume_nutrition import VolumeNutritionEstimator

MP_V2 = ROOT / "scratch" / "gt_mapping_v2_verified.json"
CACHE_DIR = ROOT / "scratch" / "bench_cache_v2"
DEPTH_DIR = CACHE_DIR / "depth_ctx"
Z_MARKER_PATH = CACHE_DIR / "z_marker_cache.json"


def norm_cls(s: str) -> str:
    return s.split("(")[0].strip().lower().replace(" ", "")


def session_key(fname: str) -> str:
    """Group multiple photos of the exact same physical serving (same logic as Exp 3)."""
    stem = Path(fname).stem
    # Strip trailing view numbers like ' (1)', '(2)', ' 3', '_1'
    s = re.sub(r"(\s*\(\d+\))+$", "", stem).strip()
    s = re.sub(r"[\s_]+\d+$", "", s).strip()
    return s.lower()


def calc_metrics(preds, gts):
    p = np.array(preds, dtype=float)
    g = np.array(gts, dtype=float)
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
        "r": round(r, 3),
    }


def main():
    mp = json.loads(MP_V2.read_text(encoding="utf-8"))
    yolo_data = json.loads((CACHE_DIR / "yolo_detections.json").read_text(encoding="utf-8"))
    z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))

    inst_by_file = defaultdict(list)
    for x in mp["instances"]:
        inst_by_file[x["file_name"]].append(x)

    vol_est = VolumeNutritionEstimator()

    # Collect per-view full-meal GT, Oracle MS-C pred, E2E pred, and group-level Oracle MS-C pred
    # Group sessions by (parent_folder, session_key, rounded_gt_mass) to guarantee exact same physical serving
    meal_sessions = defaultdict(list)
    grp_sessions = defaultdict(list)

    for fn, insts in sorted(inst_by_file.items()):
        stem = Path(fn).stem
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
        scene_cls = [x["vietfood67_class_name"] for x in insts]
        parent = Path(insts[0]["image_path"]).parent.name
        skey = f"{parent}::{session_key(fn)}"

        # Oracle MS-C per group (group by short_class per image, matching Benchmark v2 protocol)
        gt_by_grp = {}
        pred_by_grp = defaultdict(float)
        cls_by_grp = {}
        for gi, inst in enumerate(insts):
            cname = inst["vietfood67_class_name"]
            gid = inst["short_class"]
            gw = inst.get("gt_weight_g")
            gmass = float(gw) if gw is not None else 0.0
            bx1, by1, bx2, by2 = inst["bbox_xyxy"]
            b_vol = (int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy)))
            m = oracle_c[gi]
            mv = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if m.shape[:2] != (h_vol, w_vol) else m
            pm = vol_est.estimate(
                depth_map_mm=depth_mm, food_mask=mv, class_name=cname,
                mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
                K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls,
            ).mass_g
            gt_by_grp[gid] = gmass
            pred_by_grp[gid] += pm
            cls_by_grp[gid] = cname

        # E2E full meal
        ypreds = yolo_data[fn]["preds"]
        e2e_scene_cls = [p["class_name"] for p in ypreds]
        e2e_total = 0.0
        for pi, yp in enumerate(ypreds):
            if pi >= len(yolo_c):
                break
            bx1, by1, bx2, by2 = yp["bbox_xyxy"]
            b_vol = (int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy)))
            m = yolo_c[pi]
            mv = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if m.shape[:2] != (h_vol, w_vol) else m
            e2e_total += vol_est.estimate(
                depth_map_mm=depth_mm, food_mask=mv, class_name=yp["class_name"],
                mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
                K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=e2e_scene_cls,
            ).mass_g

        # Record groups
        for gid, gmass in gt_by_grp.items():
            if gmass > 0:
                gk = (skey, cls_by_grp[gid], round(gmass, 1))
                grp_sessions[gk].append({"fn": fn, "gt": gmass, "pred": pred_by_grp[gid]})

        # Record full meal (only if all groups have GT > 0)
        if all(v > 0 for v in gt_by_grp.values()) and len(gt_by_grp) > 0:
            meal_gt = sum(gt_by_grp.values())
            meal_oracle = sum(pred_by_grp.values())
            mk = (skey, round(meal_gt, 1))
            meal_sessions[mk].append({"fn": fn, "gt": meal_gt, "oracle": meal_oracle, "e2e": e2e_total})

    gc.collect()

    # Filter sessions with >= 2 views
    mv_grp = {k: v for k, v in grp_sessions.items() if len(v) >= 2}
    mv_meal = {k: v for k, v in meal_sessions.items() if len(v) >= 2}

    print(f"=== MULTI-VIEW FUSION RESULTS (ZERO PARAMETERS, ZERO LEAKAGE) ===")
    print(f"Group sessions (>=2 views): {len(mv_grp)} servings, {sum(len(v) for v in mv_grp.values())} total views")
    print(f"Meal  sessions (>=2 views): {len(mv_meal)} servings, {sum(len(v) for v in mv_meal.values())} total views\n")

    # 1. Group-level Oracle MobileSAM C
    sv_p, sv_g = [], []
    all_med_p, all_mean_p, all_g = [], [], []
    k2_med_p, k2_g = [], []
    k3_med_p, k3_g = [], []

    for k, views in mv_grp.items():
        gt = views[0]["gt"]
        preds = [v["pred"] for v in views]
        for p in preds:
            sv_p.append(p); sv_g.append(gt)
        all_med_p.append(float(np.median(preds)))
        all_mean_p.append(float(np.mean(preds)))
        all_g.append(gt)
        for pair in itertools.combinations(preds, 2):
            k2_med_p.append(float(np.mean(pair))); k2_g.append(gt)
        if len(preds) >= 3:
            for tri in itertools.combinations(preds, 3):
                k3_med_p.append(float(np.median(tri))); k3_g.append(gt)

    print("--- A. GROUP LEVEL (Oracle MobileSAM C) ---")
    print("  1-View (Single photo)  :", calc_metrics(sv_p, sv_g))
    print("  2-View Avg (all pairs) :", calc_metrics(k2_med_p, k2_g))
    print("  3-View Median (triples):", calc_metrics(k3_med_p, k3_g))
    print("  All-View Median        :", calc_metrics(all_med_p, all_g))
    print("  All-View Mean          :", calc_metrics(all_mean_p, all_g))

    # 2. Full-Meal Oracle MobileSAM C & E2E
    for mode in ("oracle", "e2e"):
        sv_p, sv_g = [], []
        all_med_p, all_mean_p, all_g = [], [], []
        k2_p, k2_g = [], []
        k3_p, k3_g = [], []
        for k, views in mv_meal.items():
            gt = views[0]["gt"]
            preds = [v[mode] for v in views]
            for p in preds:
                sv_p.append(p); sv_g.append(gt)
            all_med_p.append(float(np.median(preds)))
            all_mean_p.append(float(np.mean(preds)))
            all_g.append(gt)
            for pair in itertools.combinations(preds, 2):
                k2_p.append(float(np.mean(pair))); k2_g.append(gt)
            if len(preds) >= 3:
                for tri in itertools.combinations(preds, 3):
                    k3_p.append(float(np.median(tri))); k3_g.append(gt)

        label = "B. FULL-MEAL (Oracle MobileSAM C)" if mode == "oracle" else "C. FULL-MEAL (End-to-End YOLOv10b + MobileSAM C)"
        print(f"\n--- {label} ---")
        print("  1-View (Single photo)  :", calc_metrics(sv_p, sv_g))
        print("  2-View Avg (all pairs) :", calc_metrics(k2_p, k2_g))
        print("  3-View Median (triples):", calc_metrics(k3_p, k3_g))
        print("  All-View Median        :", calc_metrics(all_med_p, all_g))
        print("  All-View Mean          :", calc_metrics(all_mean_p, all_g))


if __name__ == "__main__":
    main()
