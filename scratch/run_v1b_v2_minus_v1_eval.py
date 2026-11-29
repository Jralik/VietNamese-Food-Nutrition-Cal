"""
V1(b) Evaluation: Strict Disjoint Split Report — Benchmark v1 (77 imgs) vs
Benchmark v2 \\ v1 (341 NEW imgs never in v1) vs Full Benchmark v2 (418 imgs),
with ZERO parameter changes (frozen production A1-C6 + MobileSAM Config C).

Outputs:
  - scratch/bench_cache_v2/v1b_disjoint_eval.json
"""
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))
from eval_segmentation_benchmark import match_boxes_one_to_one
from volume_nutrition import VolumeNutritionEstimator

MP_V1 = ROOT / "scratch" / "gt_mapping_verified.json"
MP_V2 = ROOT / "scratch" / "gt_mapping_v2_verified.json"
COCO_PATH = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\segmentation_data\annotations\instances_default.json")
CACHE_DIR = ROOT / "scratch" / "bench_cache_v2"
DEPTH_DIR = CACHE_DIR / "depth_ctx"
Z_MARKER_PATH = CACHE_DIR / "z_marker_cache.json"
OUT_JSON = CACHE_DIR / "v1b_disjoint_eval.json"


def norm_cls(s: str) -> str:
    return s.split("(")[0].strip().lower().replace(" ", "")


def rast(seg, w, h, sx, sy):
    m = np.zeros((h, w), dtype=np.uint8)
    for poly in seg:
        if len(poly) >= 6:
            pts = np.array(poly, dtype=np.float32).reshape(-1, 2)
            pts[:, 0] *= sx
            pts[:, 1] *= sy
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m.astype(bool)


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
        "median_ae": round(float(np.median(ae)), 2),
        "rmse": round(float(np.sqrt(np.mean((p - g) ** 2))), 2),
        "mape": round(float(np.mean(ape)), 2),
        "median_ape": round(float(np.median(ape)), 2),
        "mpe": round(float(np.mean((p - g) / g * 100.0)), 2),
        "r": round(r, 3),
        "r2": round(r * r, 3),
    }


def main():
    v1_mp = json.loads(MP_V1.read_text(encoding="utf-8"))
    v1_files = {x["file_name"] for x in v1_mp["instances"]}

    mp = json.loads(MP_V2.read_text(encoding="utf-8"))
    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    ann_by_id = {a["id"]: a for a in coco["annotations"]}
    yolo_data = json.loads((CACHE_DIR / "yolo_detections.json").read_text(encoding="utf-8"))
    z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))

    inst_by_file = defaultdict(list)
    for x in mp["instances"]:
        inst_by_file[x["file_name"]].append(x)

    vol_est = VolumeNutritionEstimator()

    # Buckets: "v1_overlap", "v2_only_new", "v2_all"
    buckets = {
        b: {
            "n_images": 0,
            "n_instances": 0,
            "classes": set(),
            "gt_mask_grp": ([], []),
            "ms_c_grp": ([], []),
            "e2e_matched_grp": ([], []),
            "gt_mask_meal": ([], []),
            "ms_c_meal": ([], []),
            "e2e_meal": ([], []),
            "th1": 0, "th2": 0, "fn": 0, "fp": 0,
        }
        for b in ("v1_overlap", "v2_only_new", "v2_all")
    }

    for fn, insts in sorted(inst_by_file.items()):
        is_v1 = fn in v1_files
        target_bs = ["v1_overlap", "v2_all"] if is_v1 else ["v2_only_new", "v2_all"]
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

        gt_ests, ms_ests = [], []
        for gi, inst in enumerate(insts):
            cname = inst["vietfood67_class_name"]
            bx1, by1, bx2, by2 = inst["bbox_xyxy"]
            b_vol = (int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy)))

            gm = rast(ann_by_id[inst["annotation_id"]]["segmentation"], w_vol, h_vol, sx, sy)
            gt_ests.append(vol_est.estimate(
                depth_map_mm=depth_mm, food_mask=gm, class_name=cname,
                mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
                K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls,
            ).mass_g)

            m = oracle_c[gi]
            mv = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if m.shape[:2] != (h_vol, w_vol) else m
            ms_ests.append(vol_est.estimate(
                depth_map_mm=depth_mm, food_mask=mv, class_name=cname,
                mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
                K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls,
            ).mass_g)

        y_preds = yolo_data[fn]["preds"]
        y_scene = [p["class_name"] for p in y_preds]
        y_ests = []
        for pi, p in enumerate(y_preds):
            ym = yolo_c[pi]
            ym_v = cv2.resize(ym.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if ym.shape[:2] != (h_vol, w_vol) else ym
            bx1, by1, bx2, by2 = p["bbox_xyxy"]
            b_vol = (int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy)))
            y_ests.append(vol_est.estimate(
                depth_map_mm=depth_mm, food_mask=ym_v, class_name=p["class_name"],
                mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
                K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=y_scene,
            ).mass_g)

        y_norm = [{**p, "short_class": norm_cls(p["short_class"])} for p in y_preds]
        g_norm = [{**g, "short_class": norm_cls(g["short_class"])} for g in insts]
        awr_m, rem_p1, rem_g1 = match_boxes_one_to_one(y_norm, g_norm, iou_thr=0.5, require_same_class=True)
        sub_agn, rem_p2, rem_g2 = match_boxes_one_to_one(
            [y_norm[i] for i in rem_p1], [g_norm[j] for j in rem_g1], iou_thr=0.5, require_same_class=False
        )
        pred_for_gt = {gi: pi for pi, gi, _ in awr_m}
        for spi, sgi, _ in sub_agn:
            pred_for_gt[rem_g1[sgi]] = rem_p1[spi]

        for b in target_bs:
            buckets[b]["n_images"] += 1
            buckets[b]["n_instances"] += len(insts)
            for inst in insts:
                buckets[b]["classes"].add(inst["short_class"])
            buckets[b]["th1"] += len(awr_m)
            buckets[b]["th2"] += len(sub_agn)
            buckets[b]["fn"] += len(rem_g2)
            buckets[b]["fp"] += len(rem_p2)

        grouped = defaultdict(list)
        meal_gt = meal_gtmask = meal_ms = 0.0
        meal_e2e = sum(y_ests)
        complete, has_m_only = True, False
        for gi, inst in enumerate(insts):
            stt = inst["mapping_status"]
            if stt == "exact_1to1" and inst["gt_weight_g"] is not None:
                gt_w = float(inst["gt_weight_g"])
                meal_gt += gt_w
                meal_gtmask += gt_ests[gi]
                meal_ms += ms_ests[gi]
                for b in target_bs:
                    buckets[b]["gt_mask_grp"][0].append(gt_ests[gi])
                    buckets[b]["gt_mask_grp"][1].append(gt_w)
                    buckets[b]["ms_c_grp"][0].append(ms_ests[gi])
                    buckets[b]["ms_c_grp"][1].append(gt_w)
                    if gi in pred_for_gt:
                        buckets[b]["e2e_matched_grp"][0].append(y_ests[pred_for_gt[gi]])
                        buckets[b]["e2e_matched_grp"][1].append(gt_w)
            elif stt == "grouped_multi_instance":
                grouped[inst["short_class"]].append(gi)
            elif stt == "meal_total_only":
                has_m_only = True
            else:
                complete = False

        for s_cls, gis in grouped.items():
            if insts[gis[0]]["gt_weight_g"] is None:
                continue
            gt_w = float(insts[gis[0]]["gt_weight_g"])
            g_sum = sum(gt_ests[i] for i in gis)
            m_sum = sum(ms_ests[i] for i in gis)
            meal_gt += gt_w
            meal_gtmask += g_sum
            meal_ms += m_sum
            for b in target_bs:
                buckets[b]["gt_mask_grp"][0].append(g_sum)
                buckets[b]["gt_mask_grp"][1].append(gt_w)
                buckets[b]["ms_c_grp"][0].append(m_sum)
                buckets[b]["ms_c_grp"][1].append(gt_w)
                if all(i in pred_for_gt for i in gis):
                    buckets[b]["e2e_matched_grp"][0].append(sum(y_ests[pred_for_gt[i]] for i in gis))
                    buckets[b]["e2e_matched_grp"][1].append(gt_w)

        if complete and not has_m_only and meal_gt > 0:
            for b in target_bs:
                buckets[b]["gt_mask_meal"][0].append(meal_gtmask)
                buckets[b]["gt_mask_meal"][1].append(meal_gt)
                buckets[b]["ms_c_meal"][0].append(meal_ms)
                buckets[b]["ms_c_meal"][1].append(meal_gt)
                buckets[b]["e2e_meal"][0].append(meal_e2e)
                buckets[b]["e2e_meal"][1].append(meal_gt)

        del depth_mm
        gc.collect()

    out = {}
    for bname, d in buckets.items():
        tot_gt = d["n_instances"]
        tot_p = d["th1"] + d["th2"] + d["fp"]
        out[bname] = {
            "n_images": d["n_images"],
            "n_instances": tot_gt,
            "n_classes": len(d["classes"]),
            "detection": {
                "th1": d["th1"], "th2": d["th2"], "fn": d["fn"], "fp": d["fp"],
                "loc_recall_pct": round((d["th1"] + d["th2"]) / max(1, tot_gt) * 100.0, 2),
                "cls_recall_pct": round(d["th1"] / max(1, tot_gt) * 100.0, 2),
                "loc_precision_pct": round((d["th1"] + d["th2"]) / max(1, tot_p) * 100.0, 2),
            },
            "gt_mask_grp": calc_stats(*d["gt_mask_grp"]),
            "ms_c_grp": calc_stats(*d["ms_c_grp"]),
            "e2e_matched_grp": calc_stats(*d["e2e_matched_grp"]),
            "gt_mask_meal": calc_stats(*d["gt_mask_meal"]),
            "ms_c_meal": calc_stats(*d["ms_c_meal"]),
            "e2e_meal": calc_stats(*d["e2e_meal"]),
        }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== V1(b) DISJOINT EVALUATION: v1 (77) vs v2\\v1 (NEW 341) vs v2 ALL (418) ===")
    for bname in ("v1_overlap", "v2_only_new", "v2_all"):
        o = out[bname]
        print(f"\n[{bname}] imgs={o['n_images']} | insts={o['n_instances']} | classes={o['n_classes']} | YOLO LocRec={o['detection']['loc_recall_pct']}% TH1={o['detection']['th1']} TH2={o['detection']['th2']} FN={o['detection']['fn']} FP={o['detection']['fp']}")
        for k in ("gt_mask_grp", "ms_c_grp", "e2e_matched_grp", "ms_c_meal", "e2e_meal"):
            s = o[k]
            print(f"  {k:16s} (N={s['n']:3d}) | MAE={s['mae']:5.2f}g | MAPE={s['mape']:5.2f}% | MedAPE={s['median_ape']:5.2f}% | RMSE={s['rmse']:6.2f}g | r={s['r']:.3f}")


if __name__ == "__main__":
    main()
