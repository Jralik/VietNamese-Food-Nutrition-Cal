import json, cv2, sys, numpy as np
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, ".")
from volume_nutrition import VolumeNutritionEstimator

mp = json.loads(Path("scratch/gt_mapping_v2_verified.json").read_text(encoding="utf-8"))
coco = json.loads(Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\segmentation_data\annotations\instances_default.json").read_text(encoding="utf-8"))
ann_by_id = {a["id"]: a for a in coco["annotations"]}
z_marker_map = json.loads(Path("scratch/bench_cache_v2/z_marker_cache.json").read_text(encoding="utf-8"))
inst_by_file = defaultdict(list)
for x in mp["instances"]:
    inst_by_file[x["file_name"]].append(x)
vol_est = VolumeNutritionEstimator()

def rast(seg, w, h, sx, sy):
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        if len(poly) >= 6:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)

target_cls = {"KhoQuaThit", "Canh", "Mi", "Oc", "Ca", "Sup cua", "BanhXeo", "Com chien ga", "Cha", "Thit bo"}
for fn, insts in sorted(inst_by_file.items()):
    if not any(x["short_class"] in target_cls for x in insts):
        continue
    stem = Path(fn).stem
    sc = np.load(f"scratch/bench_cache_v2/depth_ctx/scene_{stem}.npz", allow_pickle=True)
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
    for inst in insts:
        s_c = inst["short_class"]
        if s_c not in target_cls or inst["gt_weight_g"] is None:
            continue
        bx1, by1, bx2, by2 = inst["bbox_xyxy"]
        b_vol = (int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy)))
        gm = rast(ann_by_id[inst["annotation_id"]]["segmentation"], w_vol, h_vol, sx, sy)
        e = vol_est.estimate(
            depth_map_mm=depth_mm, food_mask=gm, class_name=inst["vietfood67_class_name"],
            mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
            K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls
        )
        gt = float(inst["gt_weight_g"])
        ape = abs(e.mass_g - gt) / gt * 100
        rho_u = e.mass_g / e.volume_cm3 if e.volume_cm3 > 0 else 0.0
        print(f"{s_c:11s} | {fn:26s} | GT={gt:6.1f}g Pred={e.mass_g:6.1f}g ({ape:5.1f}%) | V={e.volume_cm3:5.1f}cm3 rho={rho_u:.2f} | {scale_src:15s}")
