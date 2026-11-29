"""
Evaluate Multi-View Fusion (1-View vs 2-View vs 3-View vs All-View, session-balanced)
on Ground-Truth Detection + Ground-Truth Segmentation (Oracle GT Polygon Masks from CVAT)
across Benchmark v2 (418 images), matching the exact N=76 >=3-view meal sessions and
group sessions, plus per-serving residual error breakdown.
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

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

from volume_nutrition import VolumeNutritionEstimator

MP_V2 = ROOT / "scratch" / "gt_mapping_v2_verified.json"
COCO_PATH = Path(
    r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\segmentation_data\annotations\instances_default.json"
)
CACHE_DIR = ROOT / "scratch" / "bench_cache_v2"
DEPTH_DIR = CACHE_DIR / "depth_ctx"
Z_MARKER_PATH = CACHE_DIR / "z_marker_cache.json"
OUT_JSON = CACHE_DIR / "gt_multiview_results.json"


def session_key(fname: str) -> str:
    stem = Path(fname).stem
    s = re.sub(r"(\s*\(\d+\))+$", "", stem).strip()
    s = re.sub(r"[\s_]+\d+$", "", s).strip()
    return s.lower()


def rast(seg, w, h, sx, sy):
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        if len(poly) >= 6:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


def main():
    t0 = time.perf_counter()
    mp = json.loads(MP_V2.read_text(encoding="utf-8"))
    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    ann_by_id = {a["id"]: a for a in coco["annotations"]}
    z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))

    inst_by_file = defaultdict(list)
    for x in mp["instances"]:
        inst_by_file[x["file_name"]].append(x)

    vol_est = VolumeNutritionEstimator()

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

        zm = z_marker_map.get(fn, {}).get("z_marker_depth_mm")
        scene_cls = [x["vietfood67_class_name"] for x in insts]
        parent = Path(insts[0]["image_path"]).parent.name
        skey = f"{parent}::{session_key(fn)}"

        gt_by_grp = {}
        pred_by_grp = defaultdict(float)
        cls_by_grp = {}
        for inst in insts:
            gid = inst["short_class"]
            gw = inst.get("gt_weight_g")
            gt_by_grp[gid] = float(gw) if gw is not None else 0.0
            cls_by_grp[gid] = inst["vietfood67_class_name"]

            bx1, by1, bx2, by2 = inst["bbox_xyxy"]
            b_vol = (
                int(round(bx1 * sx)),
                int(round(by1 * sy)),
                int(round(bx2 * sx)),
                int(round(by2 * sy)),
            )
            gm = rast(ann_by_id[inst["annotation_id"]]["segmentation"], w_vol, h_vol, sx, sy)
            pm = vol_est.estimate(
                depth_map_mm=depth_mm,
                food_mask=gm,
                class_name=inst["vietfood67_class_name"],
                mm_per_pixel=mm_px,
                scale_source=scale_src,
                bbox=b_vol,
                K=K,
                depth_anchored=d_anc,
                z_marker_mm=zm,
                scene_classes=scene_cls,
            ).mass_g
            pred_by_grp[gid] += pm

        for gid, gm in gt_by_grp.items():
            if gm > 0:
                grp_sessions[(skey, cls_by_grp[gid], round(gm, 1))].append(
                    {"fn": fn, "gt": gm, "pred": pred_by_grp[gid]}
                )

        if all(v > 0 for v in gt_by_grp.values()) and gt_by_grp:
            meal_gt = sum(gt_by_grp.values())
            meal_sessions[(skey, round(meal_gt, 1))].append(
                {
                    "fn": fn,
                    "gt": meal_gt,
                    "pred": sum(pred_by_grp.values()),
                    "classes": sorted(set(cls_by_grp.values())),
                }
            )

    gc.collect()

    def eval_sessions(sessions_dict, min_views=3):
        sub = {k: v for k, v in sessions_dict.items() if len(v) >= min_views}
        rows = {}
        for label, k_views, agg in [
            ("1-View", 1, "mean"),
            ("2-View Mean", 2, "mean"),
            ("3-View Median", 3, "median"),
            ("3-View Mean", 3, "mean"),
            ("All-View Median", 0, "median"),
            ("All-View Mean", 0, "mean"),
        ]:
            maes, mapes, rmses, med_apes_per_sess, mpes = [], [], [], [], []
            all_med_preds, all_gts = [], []
            for k, views in sub.items():
                gt = views[0]["gt"]
                vals = [v["pred"] for v in views]
                if k_views == 0:
                    ests = [float(np.median(vals) if agg == "median" else np.mean(vals))]
                    all_med_preds.append(ests[0])
                    all_gts.append(gt)
                else:
                    ests = [
                        float(np.median(c) if agg == "median" else np.mean(c))
                        for c in itertools.combinations(vals, k_views)
                    ]
                maes.append(np.mean([abs(e - gt) for e in ests]))
                mapes.append(np.mean([abs(e - gt) / gt * 100.0 for e in ests]))
                med_apes_per_sess.append(np.median([abs(e - gt) / gt * 100.0 for e in ests]))
                mpes.append(np.mean([(e - gt) / gt * 100.0 for e in ests]))
                rmses.append(np.mean([(e - gt) ** 2 for e in ests]))
            r_val = float(np.corrcoef(all_med_preds, all_gts)[0, 1]) if len(all_med_preds) > 2 else None
            rows[label] = {
                "n_servings": len(sub),
                "mae": round(float(np.mean(maes)), 2),
                "rmse": round(float(np.sqrt(np.mean(rmses))), 2),
                "mape": round(float(np.mean(mapes)), 2),
                "med_ape": round(float(np.median(med_apes_per_sess)), 2),
                "mpe": round(float(np.mean(mpes)), 2),
                "r": round(r_val, 3) if r_val is not None else None,
            }
        return sub, rows

    grp_sub, grp_rows = eval_sessions(grp_sessions, min_views=3)
    meal_sub, meal_rows = eval_sessions(meal_sessions, min_views=3)

    print(f"Elapsed: {time.perf_counter() - t0:.1f}s\n")
    print(f"=== ORACLE GT DETECTION + GT SEGMENTATION: GROUP LEVEL (N={len(grp_sub)} servings with >=3 views) ===")
    for lbl, r in grp_rows.items():
        r_str = f" r={r['r']:.3f}" if r["r"] is not None else ""
        print(f"  {lbl:16s} | MAE={r['mae']:5.2f} g | RMSE={r['rmse']:6.2f} g | MAPE={r['mape']:5.2f}% | MedAPE={r['med_ape']:5.2f}% | MPE={r['mpe']:+6.2f}%{r_str}")

    print(f"\n=== ORACLE GT DETECTION + GT SEGMENTATION: FULL-MEAL LEVEL (N={len(meal_sub)} meals with >=3 views) ===")
    for lbl, r in meal_rows.items():
        r_str = f" r={r['r']:.3f}" if r["r"] is not None else ""
        print(f"  {lbl:16s} | MAE={r['mae']:5.2f} g | RMSE={r['rmse']:6.2f} g | MAPE={r['mape']:5.2f}% | MedAPE={r['med_ape']:5.2f}% | MPE={r['mpe']:+6.2f}%{r_str}")

    # Residual systematic error breakdown under All-View Median (GT Det + GT Seg)
    residuals = []
    for k, views in meal_sub.items():
        gt = views[0]["gt"]
        med_p = float(np.median([v["pred"] for v in views]))
        ape = abs(med_p - gt) / gt * 100.0
        residuals.append(
            {
                "session": k[0],
                "n_views": len(views),
                "gt_g": round(gt, 1),
                "pred_med_g": round(med_p, 1),
                "err_g": round(med_p - gt, 1),
                "ape_pct": round(ape, 2),
                "classes": views[0]["classes"],
            }
        )
    residuals.sort(key=lambda x: -x["ape_pct"])
    print("\n--- TOP 10 LARGEST RESIDUAL SYSTEMATIC ERRORS (All-View Median, GT Det + GT Seg) ---")
    for x in residuals[:10]:
        print(f"  {x['session']:32s} (k={x['n_views']}) | GT={x['gt_g']:6.1f}g Pred={x['pred_med_g']:6.1f}g ({x['err_g']:+6.1f}g, APE={x['ape_pct']:5.1f}%) | {x['classes']}")

    print("\n--- TOP 10 BEST SERVINGS (All-View Median, GT Det + GT Seg) ---")
    for x in sorted(residuals, key=lambda x: x["ape_pct"])[:10]:
        print(f"  {x['session']:32s} (k={x['n_views']}) | GT={x['gt_g']:6.1f}g Pred={x['pred_med_g']:6.1f}g ({x['err_g']:+6.1f}g, APE={x['ape_pct']:5.1f}%) | {x['classes']}")

    out = {"group_gt_multiview": grp_rows, "meal_gt_multiview": meal_rows, "meal_residuals": residuals}
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
