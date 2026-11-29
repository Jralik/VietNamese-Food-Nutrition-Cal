"""
Test principled, physically-grounded hypotheses to minimize Oracle GT-Mask MAPE
across all 52 mass-evaluated classes (aiming for <= 40% per class where physically
achievable while preserving representativeness and zero per-image overfitting).
"""
import json, sys, cv2, numpy as np
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, ".")
import pipeline_config as pc
from density_db import get_density
from scale_recovery import ScaleRecovery
from volume_nutrition import VolumeNutritionEstimator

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

# Preload scenes + check newly recovered ArUco on previously failed scenes
sr = ScaleRecovery()
scenes = {}
newly_recovered = []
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

    # Test H1: refresh ArUco using upgraded scale_recovery.py
    mm_px_new, scale_src_new, d_anc_new, zm_new = mm_px, scale_src, d_anc, zm
    if scale_src != "aruco_marker":
        img = cv2.imread(insts[0]["image_path"])
        if img is not None:
            res = sr._try_aruco(img, K=K, dist=None)
            if res is not None:
                # Rescale mm_per_pixel to h_vol/w_vol
                mm_px_new = float(res.mm_per_pixel / sx)
                scale_src_new = "aruco_marker"
                # Re-anchor depth_mm? Use marker corners median depth if tvec available
                if res.marker_corners is not None:
                    mc = res.marker_corners.astype(np.float32)
                    mc[:, 0] *= sx
                    mc[:, 1] *= sy
                    mask_m = np.zeros((h_vol, w_vol), dtype=np.uint8)
                    cv2.fillPoly(mask_m, [np.round(mc).astype(np.int32)], 1)
                    vals = depth_mm[mask_m.astype(bool)]
                    vals = vals[vals > 0]
                    if len(vals) > 0:
                        zm_new = float(np.median(vals))
                newly_recovered.append(fn)

    gms = [rast(ann_by_id[inst["annotation_id"]]["segmentation"], w_vol, h_vol, sx, sy) for inst in insts]
    bvols = []
    for inst in insts:
        bx1, by1, bx2, by2 = inst["bbox_xyxy"]
        bvols.append((int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy))))

    scenes[fn] = {
        "insts": insts,
        "depth_mm": depth_mm,
        "K": K,
        "old": (mm_px, scale_src, d_anc, zm),
        "h1": (mm_px_new, scale_src_new, d_anc_new, zm_new),
        "gms": gms,
        "bvols": bvols,
    }

print(f"Newly recovered ArUco in H1: {len(newly_recovered)} -> {newly_recovered}")

def eval_config(name, use_h1=False, mi_flat=False, khoqua_bowl=False, banhtrang_sheet=False, supcua_cup_ratio=None, oc_density=None):
    import gc
    vol_est = VolumeNutritionEstimator()
    orig_mi = pc.CLASS_TO_DISH_TYPE.get("Mi (Egg noodles)")
    orig_kq = pc.CLASS_TO_DISH_TYPE.get("Kho qua thit (Stuffed bitter melon soup)")
    if mi_flat:
        pc.CLASS_TO_DISH_TYPE["Mi (Egg noodles)"] = "flat_plate"
    if khoqua_bowl:
        pc.CLASS_TO_DISH_TYPE["Kho qua thit (Stuffed bitter melon soup)"] = "soup_bowl"

    by_cls = defaultdict(list)
    all_apes = []
    all_aes = []

    for fn, sc in scenes.items():
        insts = sc["insts"]
        mm_px, scale_src, d_anc, zm = sc["h1"] if use_h1 else sc["old"]
        scene_cls = [x["vietfood67_class_name"] for x in insts]
        ests = []
        for i, inst in enumerate(insts):
            cname = inst["vietfood67_class_name"]
            e = vol_est.estimate(
                depth_map_mm=sc["depth_mm"], food_mask=sc["gms"][i], class_name=cname,
                mm_per_pixel=mm_px, scale_source=scale_src, bbox=sc["bvols"][i],
                K=sc["K"], depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls,
            )
            mass_g = e.mass_g
            if banhtrang_sheet and cname == "Banh trang (Rice paper)":
                area_cm2 = float(sc["gms"][i].sum()) * (mm_px ** 2) / 100.0
                mean_h_mm = (e.volume_cm3 * 1000.0) / max(1.0, area_cm2 * 100.0)
                clamped_h = float(np.clip(mean_h_mm, 2.0, 5.5))
                mass_g = (area_cm2 * (clamped_h / 10.0)) * 0.40
            if oc_density is not None and cname == "Oc (Snails)":
                mass_g = e.volume_cm3 * oc_density
            if supcua_cup_ratio is not None and cname == "Sup cua (Crab soup)":
                mass_g = e.mass_g * (supcua_cup_ratio / pc.BOWL_DEPTH_RATIO)
            ests.append(mass_g)

        grouped = defaultdict(list)
        for i, inst in enumerate(insts):
            if inst["mapping_status"] == "exact_1to1" and inst["gt_weight_g"] is not None:
                gt = float(inst["gt_weight_g"])
                p = ests[i]
                by_cls[inst["short_class"]].append((p, gt))
                all_apes.append(abs(p - gt) / gt * 100.0)
                all_aes.append(abs(p - gt))
            elif inst["mapping_status"] == "grouped_multi_instance":
                grouped[inst["short_class"]].append(i)
        for s_cls, gis in grouped.items():
            if insts[gis[0]]["gt_weight_g"] is None:
                continue
            gt = float(insts[gis[0]]["gt_weight_g"])
            p = sum(ests[i] for i in gis)
            by_cls[s_cls].append((p, gt))
            all_apes.append(abs(p - gt) / gt * 100.0)
            all_aes.append(abs(p - gt))

    pc.CLASS_TO_DISH_TYPE["Mi (Egg noodles)"] = orig_mi
    pc.CLASS_TO_DISH_TYPE["Kho qua thit (Stuffed bitter melon soup)"] = orig_kq
    gc.collect()

    cls_mapes = {c: float(np.mean([abs(p - g) / g * 100.0 for p, g in recs])) for c, recs in by_cls.items()}
    over40 = [(c, cls_mapes[c], len(by_cls[c])) for c in cls_mapes if cls_mapes[c] > 40.0]
    over40.sort(key=lambda x: -x[1])
    print(f"\n[{name}] Micro MAPE={np.mean(all_apes):.2f}% | MAE={np.mean(all_aes):.2f}g | Macro MAPE={np.mean(list(cls_mapes.values())):.2f}% | Classes>40%: {len(over40)}/{len(cls_mapes)}")
    for c, m, n in over40:
        print(f"    {c:16s} (n={n:2d}): {m:5.1f}%")

eval_config("H1..H4 + KhoQuaThit->soup_bowl", use_h1=True, mi_flat=True, khoqua_bowl=True, banhtrang_sheet=True, supcua_cup_ratio=0.58, oc_density=1.45)
