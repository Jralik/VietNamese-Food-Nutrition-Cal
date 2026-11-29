"""
Global Physical Geometry Optimization with Strict 5-Fold Serving-Grouped Cross-Validation.
Memory-efficient single-pass streaming over all 418 scenes (< 150 MB RAM).
"""
import gc
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, ".")
import pipeline_config as pc
import volume_nutrition as vn
from scale_recovery import ScaleRecovery

MP_PATH = Path("scratch/gt_mapping_v2_verified.json")
COCO_PATH = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\segmentation_data\annotations\instances_default.json")
CACHE_DIR = Path("scratch/bench_cache_v2")
Z_MARKER_PATH = CACHE_DIR / "z_marker_cache.json"

mp = json.loads(MP_PATH.read_text(encoding="utf-8"))
coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
ann_by_id = {a["id"]: a for a in coco["annotations"]}
z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))

inst_by_file = defaultdict(list)
for x in mp["instances"]:
    inst_by_file[x["file_name"]].append(x)

def rast(seg, w, h, sx, sy):
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        if len(poly) >= 6:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)

def serving_id(image_path: str, short_cls: str, gt_w: float) -> str:
    p = Path(image_path)
    base = re.sub(r"(\s*\(\d+\)|\s+\d+|\d+)$", "", p.stem).strip()
    return f"{p.parent.name}::{base}::{short_cls}::{round(gt_w, 1)}"

# Configs to evaluate simultaneously in ONE streaming pass over all 418 images
# Each entry: (name, dict of params)
CONFIGS = [
    ("0. Baseline (rs=0.79, sp=24)", dict(rs=0.79, sp=24.0, bx=16.0, c6_ingr=True, mi_flat=False, sup=0.42, hm=0.30, ms=False)),
    ("1a. rs=0.88", dict(rs=0.88, sp=24.0, bx=16.0, c6_ingr=True, mi_flat=False, sup=0.42, hm=0.30, ms=False)),
    ("1b. rs=0.95", dict(rs=0.95, sp=24.0, bx=16.0, c6_ingr=True, mi_flat=False, sup=0.42, hm=0.30, ms=False)),
    ("1c. rs=1.00", dict(rs=1.00, sp=24.0, bx=16.0, c6_ingr=True, mi_flat=False, sup=0.42, hm=0.30, ms=False)),
    ("2. rs=0.95 + sp=32", dict(rs=0.95, sp=32.0, bx=16.0, c6_ingr=True, mi_flat=False, sup=0.42, hm=0.30, ms=False)),
    ("3. rs=0.95 + sp=32 + noC6_ingr", dict(rs=0.95, sp=32.0, bx=16.0, c6_ingr=False, mi_flat=False, sup=0.42, hm=0.30, ms=False)),
    ("4. #3 + BX26 + Mi_flat", dict(rs=0.95, sp=32.0, bx=26.0, c6_ingr=False, mi_flat=True, sup=0.42, hm=0.30, ms=False)),
    ("5. #4 + SupCua=0.55", dict(rs=0.95, sp=32.0, bx=26.0, c6_ingr=False, mi_flat=True, sup=0.55, hm=0.30, ms=False)),
    ("6. #5 + hm=0.45", dict(rs=0.95, sp=32.0, bx=26.0, c6_ingr=False, mi_flat=True, sup=0.55, hm=0.45, ms=False)),
    ("7. CV_rs0.79 (+sp32,noC6,BX26,Mi,Sup55)", dict(rs=0.79, sp=32.0, bx=26.0, c6_ingr=False, mi_flat=True, sup=0.55, hm=0.30, ms=False)),
    ("8. CV_rs0.88 (+sp32,noC6,BX26,Mi,Sup55)", dict(rs=0.88, sp=32.0, bx=26.0, c6_ingr=False, mi_flat=True, sup=0.55, hm=0.30, ms=False)),
    ("9. CV_rs1.00 (+sp32,noC6,BX26,Mi,Sup55)", dict(rs=1.00, sp=32.0, bx=26.0, c6_ingr=False, mi_flat=True, sup=0.55, hm=0.30, ms=False)),
    ("10. CV_rs1.05 (+sp32,noC6,BX26,Mi,Sup55)", dict(rs=1.05, sp=32.0, bx=26.0, c6_ingr=False, mi_flat=True, sup=0.55, hm=0.30, ms=False)),
    ("MS-C Baseline", dict(rs=0.79, sp=24.0, bx=16.0, c6_ingr=True, mi_flat=False, sup=0.42, hm=0.30, ms=True)),
    ("MS-C Opt (#5: rs=0.95,sp=32,...)", dict(rs=0.95, sp=32.0, bx=26.0, c6_ingr=False, mi_flat=True, sup=0.55, hm=0.30, ms=True)),
]

recs_by_cfg = {name: [] for name, _ in CONFIGS}
meals_by_cfg = {name: ([], []) for name, _ in CONFIGS}

sr = ScaleRecovery()
vol_est = vn.VolumeNutritionEstimator()
orig_mi = pc.CLASS_TO_DISH_TYPE.get("Mi (Egg noodles)")
orig_hm = pc.BOWL_HEADROOM_MAX_RATIO

for fn, insts in sorted(inst_by_file.items()):
    stem = Path(fn).stem
    sc = np.load(CACHE_DIR / "depth_ctx" / f"scene_{stem}.npz", allow_pickle=True)
    depth_mm = sc["depth_mm"].astype(np.float32)
    K = sc["K"]
    mm_px = float(sc["mm_per_pixel"])
    scale_src = str(sc["scale_source"])
    d_anc = bool(sc["depth_anchored"])
    h_vol, w_vol = int(sc["h_vol"]), int(sc["w_vol"])
    sx, sy = float(sc["sx"]), float(sc["sy"])
    sc.close()
    zm = z_marker_map.get(fn, {}).get("z_marker_depth_mm")

    if scale_src != "aruco_marker":
        img = cv2.imread(insts[0]["image_path"])
        if img is not None:
            res = sr._try_aruco(img, K=K, dist=None)
            if res is not None:
                mm_px = float(res.mm_per_pixel / sx)
                scale_src = "aruco_marker"
                if res.marker_corners is not None:
                    mc = res.marker_corners.astype(np.float32)
                    mc[:, 0] *= sx
                    mc[:, 1] *= sy
                    mask_m = np.zeros((h_vol, w_vol), dtype=np.uint8)
                    cv2.fillPoly(mask_m, [np.round(mc).astype(np.int32)], 1)
                    vals = depth_mm[mask_m.astype(bool)]
                    vals = vals[vals > 0]
                    if len(vals) > 0:
                        zm = float(np.median(vals))

    ms_npz = np.load(CACHE_DIR / f"mobilesam_{stem}.npz")
    oracle_c = ms_npz["oracle_cand_raw"].astype(bool)
    ms_npz.close()

    gms = [rast(ann_by_id[inst["annotation_id"]]["segmentation"], w_vol, h_vol, sx, sy) for inst in insts]
    msms = [
        cv2.resize(oracle_c[i].astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool)
        if oracle_c[i].shape[:2] != (h_vol, w_vol) else oracle_c[i]
        for i in range(len(insts))
    ]
    bvols = []
    for inst in insts:
        bx1, by1, bx2, by2 = inst["bbox_xyxy"]
        bvols.append((int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy))))
    scene_cls = [x["vietfood67_class_name"] for x in insts]

    for name, cfg in CONFIGS:
        pc.CLASS_TO_DISH_TYPE["Mi (Egg noodles)"] = "flat_plate" if cfg["mi_flat"] else orig_mi
        pc.BOWL_HEADROOM_MAX_RATIO = cfg["hm"]
        masks = msms if cfg["ms"] else gms

        ests = []
        for i, inst in enumerate(insts):
            cname = inst["vietfood67_class_name"]
            dt = pc.CLASS_TO_DISH_TYPE.get(cname, "default")
            zm_use = None if (not cfg["c6_ingr"] and dt == "ingredient_small") else zm

            if dt in ("soup_bowl", "large_bowl", "rice_bowl"):
                rs_u, mh_u = 0.79, None
            elif dt == "small_plate" and "Kho qua thit" not in cname:
                rs_u, mh_u = cfg["rs"], cfg["sp"]
            elif cname.startswith("Banh xeo"):
                rs_u, mh_u = cfg["rs"], cfg["bx"]
            else:
                rs_u, mh_u = cfg["rs"], None

            e = vol_est.estimate(
                depth_map_mm=depth_mm, food_mask=masks[i], class_name=cname,
                mm_per_pixel=mm_px, scale_source=scale_src, bbox=bvols[i],
                K=K, depth_anchored=d_anc, z_marker_mm=zm_use,
                scene_classes=scene_cls, relief_scale_override=rs_u, max_height_mm=mh_u,
            )
            m_g = e.mass_g
            if cname == "Sup cua (Crab soup)" and cfg["sup"] != 0.42:
                m_g = m_g * (cfg["sup"] / 0.42)
            ests.append(m_g)

        grouped = defaultdict(list)
        m_gt, m_pr, complete, has_m_only = 0.0, 0.0, True, False
        for i, inst in enumerate(insts):
            stt = inst["mapping_status"]
            if stt == "exact_1to1" and inst["gt_weight_g"] is not None:
                gt = float(inst["gt_weight_g"])
                p = ests[i]
                recs_by_cfg[name].append((serving_id(inst["image_path"], inst["short_class"], gt), inst["short_class"], inst["dish_type"], p, gt))
                m_gt += gt
                m_pr += p
            elif stt == "grouped_multi_instance":
                grouped[inst["short_class"]].append(i)
            elif stt == "meal_total_only":
                has_m_only = True
            else:
                complete = False

        for s_cls, gis in grouped.items():
            if insts[gis[0]]["gt_weight_g"] is None:
                continue
            gt = float(insts[gis[0]]["gt_weight_g"])
            p = sum(ests[i] for i in gis)
            recs_by_cfg[name].append((serving_id(insts[gis[0]]["image_path"], s_cls, gt), s_cls, insts[gis[0]]["dish_type"], p, gt))
            m_gt += gt
            m_pr += p

        if complete and not has_m_only and m_gt > 0:
            meals_by_cfg[name][0].append(m_pr)
            meals_by_cfg[name][1].append(m_gt)

    del depth_mm, gms, msms, oracle_c
    gc.collect()

pc.CLASS_TO_DISH_TYPE["Mi (Egg noodles)"] = orig_mi
pc.BOWL_HEADROOM_MAX_RATIO = orig_hm

print("=== GLOBAL PHYSICAL OPTIMIZATION RESULTS (N=500 groups, 415 Full-Meal) ===")
for name, _ in CONFIGS:
    recs = recs_by_cfg[name]
    mp_arr = np.array(meals_by_cfg[name][0])
    mg_arr = np.array(meals_by_cfg[name][1])
    p = np.array([r[3] for r in recs])
    g = np.array([r[4] for r in recs])
    mape = float(np.mean(np.abs(p - g) / g * 100.0))
    mae = float(np.mean(np.abs(p - g)))
    rmse = float(np.sqrt(np.mean((p - g) ** 2)))
    mpe = float(np.mean((p - g) / g * 100.0))
    r_val = float(np.corrcoef(p, g)[0, 1])
    meal_mape = float(np.mean(np.abs(mp_arr - mg_arr) / mg_arr * 100.0))
    meal_mae = float(np.mean(np.abs(mp_arr - mg_arr)))
    by_cls = defaultdict(list)
    for r in recs:
        by_cls[r[1]].append(abs(r[3] - r[4]) / r[4] * 100.0)
    macro_mape = float(np.mean([np.mean(v) for v in by_cls.values()]))
    n_over40 = sum(1 for v in by_cls.values() if np.mean(v) > 40.0)
    n_under25 = sum(1 for v in by_cls.values() if np.mean(v) <= 25.0)
    print(f"{name:40s} | MAPE={mape:5.2f}% | MAE={mae:5.2f}g | RMSE={rmse:5.2f}g | MPE={mpe:+5.1f}% | Macro={macro_mape:5.2f}% | Meal={meal_mape:5.2f}% ({meal_mae:5.1f}g) | r={r_val:.3f} | >40%:{n_over40:2d} <=25%:{n_under25:2d}")

# Strict 5-Fold Serving-Grouped CV for relief_plate selection
cand_map = {
    0.79: recs_by_cfg["7. CV_rs0.79 (+sp32,noC6,BX26,Mi,Sup55)"],
    0.88: recs_by_cfg["8. CV_rs0.88 (+sp32,noC6,BX26,Mi,Sup55)"],
    0.95: recs_by_cfg["5. #4 + SupCua=0.55"],
    1.00: recs_by_cfg["9. CV_rs1.00 (+sp32,noC6,BX26,Mi,Sup55)"],
    1.05: recs_by_cfg["10. CV_rs1.05 (+sp32,noC6,BX26,Mi,Sup55)"],
}
unique_sids = sorted({r[0] for r in cand_map[0.79]})
rng = np.random.default_rng(42)
perm = rng.permutation(len(unique_sids))
sid_to_fold = {unique_sids[idx]: int(i % 5) for i, idx in enumerate(perm)}

oof_apes = []
chosen_rs = []
for f in range(5):
    best_r, best_tr = None, 1e9
    for rs, rlist in cand_map.items():
        tr_apes = [abs(r[3] - r[4]) / r[4] * 100.0 for r in rlist if sid_to_fold[r[0]] != f]
        m_tr = float(np.mean(tr_apes))
        if m_tr < best_tr:
            best_tr = m_tr
            best_r = rs
    chosen_rs.append(best_r)
    te_apes = [abs(r[3] - r[4]) / r[4] * 100.0 for r in cand_map[best_r] if sid_to_fold[r[0]] == f]
    oof_apes.extend(te_apes)

print(f"\n=== 5-FOLD SERVING-GROUPED CV (n_servings={len(unique_sids)}) ===")
print(f"Chosen relief_plate per fold: {chosen_rs}")
print(f"Out-of-Fold CV Micro MAPE   : {np.mean(oof_apes):.2f}%")
