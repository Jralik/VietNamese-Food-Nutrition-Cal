"""Isolated 418-image evaluation of parent-child mask overlap deduplication (Option B).

Strictly READ-ONLY on all frozen caches (`scratch/bench_cache_v2/`) and production code.
Uses exact Config C masks (`mobilesam_*.npz`: `oracle_cand_raw` & `yolo_cand_raw`),
exact frozen depth/scale context (`depth_ctx/scene_*.npz`, `z_marker_cache.json`),
and the exact serving_id split (`scratch/exp_mobilesam_audit/split_serving_ids.json`:
Dev/Val = 131 imgs / 37 servings, Hold-out Test = 287 imgs / 88 servings).

Evaluated variants on top of Config C:
  - C_base            : Production Config C (no overlap dedup)
  - B1_diff_050       : Exclusive Pixel Ownership — subtract smaller mask from larger
                        different-class mask when IoM(small, large) >= 0.50
  - B1_all_050        : Exclusive Pixel Ownership — subtract smaller from larger for ANY
                        pair (same or different class) when IoM(small, large) >= 0.50
  - B1_diff_030       : Sensitivity check — different-class subtraction at IoM >= 0.30
  - B2_drop_child_050 : Drop smaller different-class child detection when IoM >= 0.50
  - B2_drop_parent_050: Drop larger different-class parent detection when IoM >= 0.50
                        and union of contained children covers >= 50% of parent (or >=2 children)

Outputs:
  - scratch/exp_overlap_dedup/results_overlap_dedup.json
  - scratch/exp_overlap_dedup/report_overlap_dedup.md
"""

import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

import pipeline_config as pc
from eval_segmentation_benchmark import match_boxes_one_to_one
from volume_nutrition import VolumeNutritionEstimator

MP_PATH = ROOT / "scratch" / "gt_mapping_v2_verified.json"
FROZEN_CACHE = ROOT / "scratch" / "bench_cache_v2"
DEPTH_DIR = FROZEN_CACHE / "depth_ctx"
Z_MARKER_PATH = FROZEN_CACHE / "z_marker_cache.json"
SPLIT_PATH = ROOT / "scratch" / "exp_mobilesam_audit" / "split_serving_ids.json"

OUT_DIR = ROOT / "scratch" / "exp_overlap_dedup"
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_JSON = OUT_DIR / "results_overlap_dedup.json"
OUT_MD = OUT_DIR / "report_overlap_dedup.md"


def norm_cls(s: str) -> str:
    return s.split("(")[0].strip().lower().replace(" ", "")


def compute_overlap_pairs(masks: list, classes: list):
    """Return all ordered pairs (small_idx, large_idx, iom, iou, inter_px, same_class)."""
    n = len(masks)
    areas = [int(m.sum()) for m in masks]
    pairs = []
    for i in range(n):
        if areas[i] == 0:
            continue
        for j in range(i + 1, n):
            if areas[j] == 0:
                continue
            inter = int((masks[i] & masks[j]).sum())
            if inter == 0:
                continue
            if areas[i] <= areas[j]:
                sm, lg = i, j
            else:
                sm, lg = j, i
            iom = float(inter) / float(areas[sm])
            union = areas[sm] + areas[lg] - inter
            iou = float(inter) / float(union) if union > 0 else 0.0
            pairs.append({
                "small_idx": sm,
                "large_idx": lg,
                "small_cls": classes[sm],
                "large_cls": classes[lg],
                "small_area": areas[sm],
                "large_area": areas[lg],
                "inter_px": inter,
                "iom": round(iom, 4),
                "iou": round(iou, 4),
                "same_class": norm_cls(classes[sm]) == norm_cls(classes[lg]),
            })
    return pairs


def apply_variant(masks: list, classes: list, variant: str):
    """Return (new_masks_list, keep_flags_list, modified_bool)."""
    n = len(masks)
    if variant == "C_base" or n <= 1:
        return list(masks), [True] * n, False

    pairs = compute_overlap_pairs(masks, classes)
    new_masks = [m.copy() for m in masks]
    keep = [True] * n
    modified = False

    if variant in ("B1_diff_050", "B1_all_050", "B1_diff_030"):
        thr = 0.30 if variant == "B1_diff_030" else 0.50
        allow_same = (variant == "B1_all_050")
        orig_areas = [int(m.sum()) for m in masks]
        # Process from smallest child upward so nested overlaps resolve cleanly
        for pr in sorted(pairs, key=lambda x: x["small_area"]):
            if pr["iom"] < thr:
                continue
            if not allow_same and pr["same_class"]:
                continue
            sm, lg = pr["small_idx"], pr["large_idx"]
            if not keep[sm] or not keep[lg]:
                continue
            before = int(new_masks[lg].sum())
            new_masks[lg] = new_masks[lg] & (~new_masks[sm])
            after = int(new_masks[lg].sum())
            if after != before:
                modified = True
            if orig_areas[lg] > 0 and (after / float(orig_areas[lg])) < 0.05:
                keep[lg] = False
        return new_masks, keep, modified

    if variant == "B2_drop_child_050":
        for pr in pairs:
            if pr["iom"] >= 0.50 and not pr["same_class"]:
                if keep[pr["small_idx"]]:
                    keep[pr["small_idx"]] = False
                    modified = True
        return new_masks, keep, modified

    if variant == "B2_drop_parent_050":
        children_by_parent = defaultdict(list)
        for pr in pairs:
            if pr["iom"] >= 0.50 and not pr["same_class"]:
                children_by_parent[pr["large_idx"]].append(pr["small_idx"])
        for lg, ch_list in children_by_parent.items():
            union_ch = np.zeros_like(masks[lg], dtype=bool)
            for ch in ch_list:
                union_ch |= masks[ch]
            cov = float((union_ch & masks[lg]).sum()) / max(1.0, float(masks[lg].sum()))
            if len(ch_list) >= 2 or cov >= 0.50:
                keep[lg] = False
                modified = True
        return new_masks, keep, modified

    raise ValueError(variant)


def summarize_mass(preds: list, gts: list) -> dict:
    if not preds:
        return {"n": 0, "mae_g": None, "rmse_g": None, "mape_pct": None, "bias_g": None}
    p = np.asarray(preds, dtype=np.float64)
    g = np.asarray(gts, dtype=np.float64)
    err = p - g
    abs_err = np.abs(err)
    ape = abs_err / np.maximum(g, 1e-6) * 100.0
    return {
        "n": int(len(preds)),
        "mae_g": round(float(np.mean(abs_err)), 2),
        "rmse_g": round(float(np.sqrt(np.mean(err ** 2))), 2),
        "mape_pct": round(float(np.mean(ape)), 2),
        "bias_g": round(float(np.mean(err)), 2),
    }


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    t0 = time.perf_counter()
    mp = json.loads(MP_PATH.read_text(encoding="utf-8"))
    inst_by_fn = defaultdict(list)
    for x in mp["instances"]:
        inst_by_fn[x["file_name"]].append(x)
    files = sorted(inst_by_fn.keys())

    split_obj = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    dev_set = set(split_obj["dev_files"])
    test_set = set(split_obj["test_files"])

    yolo_data = json.loads((FROZEN_CACHE / "yolo_detections.json").read_text(encoding="utf-8"))
    z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))
    vol_est = VolumeNutritionEstimator()

    variants = [
        "C_base",
        "B1_diff_050",
        "B1_all_050",
        "B1_diff_030",
        "B2_drop_child_050",
        "B2_drop_parent_050",
    ]

    # Metrics accumulators
    e2e_meal = {sp: {v: ([], []) for v in variants} for sp in ("dev", "test", "all")}
    e2e_meal_overlap_diff050 = {sp: {v: ([], []) for v in variants} for sp in ("dev", "test", "all")}
    e2e_meal_overlap_any050 = {sp: {v: ([], []) for v in variants} for sp in ("dev", "test", "all")}
    e2e_grp = {sp: {v: ([], []) for v in variants} for sp in ("dev", "test", "all")}
    oracle_meal = {sp: {v: ([], []) for v in variants} for sp in ("dev", "test", "all")}
    oracle_grp = {sp: {v: ([], []) for v in variants} for sp in ("dev", "test", "all")}

    overlap_audit_e2e = []
    overlap_audit_oracle = []
    affected_cases_e2e = []

    print(f"Evaluating {len(variants)} overlap-dedup variants across {len(files)} images (Dev={len(dev_set)}, Test={len(test_set)})...", flush=True)

    for idx_fn, fn in enumerate(files):
        stem = Path(fn).stem
        insts = inst_by_fn[fn]
        sp_tag = "dev" if fn in dev_set else "test"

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

        dc = np.load(FROZEN_CACHE / f"mobilesam_{stem}.npz")
        def _resize_stack(arr):
            out = []
            for i in range(len(arr)):
                m = arr[i].astype(bool)
                if m.shape[:2] != (h_vol, w_vol):
                    m = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool)
                out.append(m)
            return out

        o_masks = _resize_stack(dc["oracle_cand_raw"])
        y_masks = _resize_stack(dc["yolo_cand_raw"])
        dc.close()

        o_boxes_vol = [[x["bbox_xyxy"][0]*sx, x["bbox_xyxy"][1]*sy, x["bbox_xyxy"][2]*sx, x["bbox_xyxy"][3]*sy] for x in insts]
        o_classes = [x["vietfood67_class_name"] for x in insts]
        o_short = [x["short_class"] for x in insts]

        y_preds = yolo_data[fn]["preds"]
        y_boxes_vol = [[p["bbox_xyxy"][0]*sx, p["bbox_xyxy"][1]*sy, p["bbox_xyxy"][2]*sx, p["bbox_xyxy"][3]*sy] for p in y_preds]
        y_classes = [p["class_name"] for p in y_preds]
        y_short = [p["short_class"] for p in y_preds]

        # Match YOLO to GT (identical to run_exp_a_f.py)
        y_norm = [{**p, "short_class": norm_cls(p["short_class"])} for p in y_preds]
        g_norm = [{**g, "short_class": norm_cls(g["short_class"])} for g in insts]
        awr_m, rem_p1, rem_g1 = match_boxes_one_to_one(y_norm, g_norm, iou_thr=0.5, require_same_class=True)
        sub_agn, _, _ = match_boxes_one_to_one(
            [y_norm[i] for i in rem_p1], [g_norm[j] for j in rem_g1], iou_thr=0.5, require_same_class=False
        )
        all_matches = list(awr_m) + [(rem_p1[sp], rem_g1[sg], iou) for sp, sg, iou in sub_agn]
        pred_for_gt = {gi: pi for pi, gi, _ in all_matches}

        # Overlap audit
        y_pairs = compute_overlap_pairs(y_masks, y_short)
        o_pairs = compute_overlap_pairs(o_masks, o_short)
        y_diff050 = [p for p in y_pairs if p["iom"] >= 0.50 and not p["same_class"]]
        y_any050 = [p for p in y_pairs if p["iom"] >= 0.50]
        y_diff030 = [p for p in y_pairs if p["iom"] >= 0.30 and not p["same_class"]]
        o_diff050 = [p for p in o_pairs if p["iom"] >= 0.50 and not p["same_class"]]
        o_any050 = [p for p in o_pairs if p["iom"] >= 0.50]

        if y_any050 or y_diff030:
            overlap_audit_e2e.append({
                "file_name": fn,
                "split": sp_tag,
                "gt_classes": o_short,
                "yolo_classes": y_short,
                "pairs_iom_ge_030": [p for p in y_pairs if p["iom"] >= 0.30],
            })
        if o_any050:
            overlap_audit_oracle.append({
                "file_name": fn,
                "split": sp_tag,
                "gt_classes": o_short,
                "pairs_iom_ge_050": o_any050,
            })

        # Compute GT meal target (identical to run_exp_a_f.py)
        grouped = defaultdict(list)
        meal_gt = 0.0
        complete, has_m_only = True, False
        for gi, inst in enumerate(insts):
            stt = inst["mapping_status"]
            if stt == "exact_1to1" and inst["gt_weight_g"] is not None:
                meal_gt += float(inst["gt_weight_g"])
            elif stt == "grouped_multi_instance":
                grouped[inst["short_class"]].append(gi)
            elif stt == "meal_total_only":
                has_m_only = True
            else:
                complete = False
        for s_cls, gis in grouped.items():
            if insts[gis[0]]["gt_weight_g"] is not None:
                meal_gt += float(insts[gis[0]]["gt_weight_g"])
        # Also recover meal_total_only GT weight if present on the instances!
        meal_only_gt = None
        if has_m_only and complete:
            ws = [float(x["gt_weight_g"]) for x in insts if x.get("gt_weight_g") is not None]
            if ws:
                meal_only_gt = ws[0]

        has_full_meal_gt = (complete and not has_m_only and meal_gt > 0)

        # Memoize volume estimation per (index, mask_hash, scene_cls_tuple)
        y_memo = {}
        o_memo = {}

        def _est_mass(memo, idx_item, mask, cls_name, bbox_xyxy, scene_cls_list):
            if not mask.any():
                return 0.0
            key = (idx_item, hash(mask.tobytes()), tuple(scene_cls_list))
            if key not in memo:
                bv = tuple(int(round(v)) for v in bbox_xyxy)
                e = vol_est.estimate(
                    depth_map_mm=depth_mm,
                    food_mask=mask,
                    class_name=cls_name,
                    mm_per_pixel=mm_px,
                    scale_source=scale_src,
                    bbox=bv,
                    K=K,
                    depth_anchored=d_anc,
                    z_marker_mm=zm,
                    scene_classes=scene_cls_list,
                )
                memo[key] = float(e.mass_g)
            return memo[key]

        case_row = None
        if y_any050 or y_diff030:
            case_row = {
                "file_name": fn,
                "split": sp_tag,
                "gt_classes": o_short,
                "yolo_classes": y_short,
                "mapping_statuses": sorted({x["mapping_status"] for x in insts}),
                "meal_gt_g": round(meal_gt, 1) if has_full_meal_gt else (round(meal_only_gt, 1) if meal_only_gt else None),
                "has_full_meal_gt": has_full_meal_gt,
                "pairs_ge_030": [
                    f"{p['small_cls']} in {p['large_cls']} (IoM={p['iom']:.2f}, same={p['same_class']})"
                    for p in y_pairs if p["iom"] >= 0.30
                ],
                "pred_meal_by_variant": {},
            }

        for v in variants:
            # --- E2E ---
            ym_v, ykeep_v, _ = apply_variant(y_masks, y_short, v)
            active_y_cls = [y_classes[i] for i in range(len(y_preds)) if ykeep_v[i]]
            y_masses = []
            for pi in range(len(y_preds)):
                if not ykeep_v[pi]:
                    y_masses.append(0.0)
                else:
                    y_masses.append(_est_mass(y_memo, pi, ym_v[pi], y_classes[pi], y_boxes_vol[pi], active_y_cls))

            # --- Oracle ---
            om_v, okeep_v, _ = apply_variant(o_masks, o_short, v)
            active_o_cls = [o_classes[i] for i in range(len(insts)) if okeep_v[i]]
            o_masses = []
            for gi in range(len(insts)):
                if not okeep_v[gi]:
                    o_masses.append(0.0)
                else:
                    o_masses.append(_est_mass(o_memo, gi, om_v[gi], o_classes[gi], o_boxes_vol[gi], active_o_cls))

            # Aggregate groups
            for gi, inst in enumerate(insts):
                if inst["mapping_status"] == "exact_1to1" and inst["gt_weight_g"] is not None:
                    gt_w = float(inst["gt_weight_g"])
                    for tg in (sp_tag, "all"):
                        oracle_grp[tg][v][0].append(o_masses[gi])
                        oracle_grp[tg][v][1].append(gt_w)
                        if gi in pred_for_gt:
                            e2e_grp[tg][v][0].append(y_masses[pred_for_gt[gi]])
                            e2e_grp[tg][v][1].append(gt_w)
            for s_cls, gis in grouped.items():
                if insts[gis[0]]["gt_weight_g"] is None:
                    continue
                gt_w = float(insts[gis[0]]["gt_weight_g"])
                pr_o = sum(o_masses[i] for i in gis)
                for tg in (sp_tag, "all"):
                    oracle_grp[tg][v][0].append(pr_o)
                    oracle_grp[tg][v][1].append(gt_w)
                    if all(i in pred_for_gt for i in gis):
                        e2e_grp[tg][v][0].append(sum(y_masses[pred_for_gt[i]] for i in gis))
                        e2e_grp[tg][v][1].append(gt_w)

            if has_full_meal_gt:
                meal_y_pr = float(sum(y_masses))
                meal_o_pr = float(sum(o_masses))
                for tg in (sp_tag, "all"):
                    e2e_meal[tg][v][0].append(meal_y_pr)
                    e2e_meal[tg][v][1].append(meal_gt)
                    oracle_meal[tg][v][0].append(meal_o_pr)
                    oracle_meal[tg][v][1].append(meal_gt)
                    if y_diff050:
                        e2e_meal_overlap_diff050[tg][v][0].append(meal_y_pr)
                        e2e_meal_overlap_diff050[tg][v][1].append(meal_gt)
                    if y_any050:
                        e2e_meal_overlap_any050[tg][v][0].append(meal_y_pr)
                        e2e_meal_overlap_any050[tg][v][1].append(meal_gt)

            if case_row is not None:
                case_row["pred_meal_by_variant"][v] = round(float(sum(y_masses)), 1)

        if case_row is not None:
            affected_cases_e2e.append(case_row)

        if (idx_fn + 1) % 100 == 0 or (idx_fn + 1) == len(files):
            print(f"  [{idx_fn+1}/{len(files)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_images": len(files),
        "dev_images": len(dev_set),
        "test_images": len(test_set),
        "overlap_audit": {
            "e2e_images_with_diff_iom_ge_050": sum(
                1 for r in overlap_audit_e2e
                if any(p["iom"] >= 0.50 and not p["same_class"] for p in r["pairs_iom_ge_030"])
            ),
            "e2e_images_with_same_iom_ge_050": sum(
                1 for r in overlap_audit_e2e
                if any(p["iom"] >= 0.50 and p["same_class"] for p in r["pairs_iom_ge_030"])
            ),
            "e2e_images_with_any_iom_ge_050": sum(
                1 for r in overlap_audit_e2e
                if any(p["iom"] >= 0.50 for p in r["pairs_iom_ge_030"])
            ),
            "e2e_images_with_diff_iom_ge_030": sum(
                1 for r in overlap_audit_e2e
                if any(p["iom"] >= 0.30 and not p["same_class"] for p in r["pairs_iom_ge_030"])
            ),
            "oracle_images_with_any_iom_ge_050": len(overlap_audit_oracle),
            "oracle_images_with_diff_iom_ge_050": sum(
                1 for r in overlap_audit_oracle
                if any(not p["same_class"] for p in r["pairs_iom_ge_050"])
            ),
        },
        "e2e_full_meal": {sp: {v: summarize_mass(*e2e_meal[sp][v]) for v in variants} for sp in ("dev", "test", "all")},
        "e2e_full_meal_overlap_diff050": {
            sp: {v: summarize_mass(*e2e_meal_overlap_diff050[sp][v]) for v in variants}
            for sp in ("dev", "test", "all")
        },
        "e2e_full_meal_overlap_any050": {
            sp: {v: summarize_mass(*e2e_meal_overlap_any050[sp][v]) for v in variants}
            for sp in ("dev", "test", "all")
        },
        "e2e_group": {sp: {v: summarize_mass(*e2e_grp[sp][v]) for v in variants} for sp in ("dev", "test", "all")},
        "oracle_full_meal": {sp: {v: summarize_mass(*oracle_meal[sp][v]) for v in variants} for sp in ("dev", "test", "all")},
        "oracle_group": {sp: {v: summarize_mass(*oracle_grp[sp][v]) for v in variants} for sp in ("dev", "test", "all")},
        "affected_cases_e2e": affected_cases_e2e,
        "overlap_audit_oracle": overlap_audit_oracle,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build clean Markdown report
    lines = []
    lines.append("# Kiểm chứng độc lập B — Khử chồng lấn mask cha–con trên 418 ảnh (Config C)")
    lines.append("")
    lines.append(f"- **Tập dữ liệu:** 418 ảnh (`Dev/Val = {len(dev_set)}`, `Hold-out Test = {len(test_set)}`), chỉ đọc trên cache đóng băng Config C.")
    oa = summary["overlap_audit"]
    lines.append(f"- **Tần suất chồng lấn YOLO E2E:** `{oa['e2e_images_with_diff_iom_ge_050']}/418` ảnh có cặp **khác lớp** `IoM >= 0.50`; `{oa['e2e_images_with_same_iom_ge_050']}/418` ảnh có cặp **cùng lớp** `IoM >= 0.50`; `{oa['e2e_images_with_any_iom_ge_050']}/418` ảnh bất kỳ `IoM >= 0.50`; `{oa['e2e_images_with_diff_iom_ge_030']}/418` ảnh khác lớp `IoM >= 0.30`.")
    lines.append(f"- **Tần suất chồng lấn Oracle GT:** `{oa['oracle_images_with_diff_iom_ge_050']}/418` ảnh khác lớp `IoM >= 0.50` (`{oa['oracle_images_with_any_iom_ge_050']}/418` bất kỳ).")
    lines.append("")

    def _tbl(title, block):
        lines.append(f"## {title}")
        lines.append("")
        lines.append("| Biến thể | Split | N | MAE (g) | RMSE (g) | MAPE (%) | Bias (g) |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for sp in ("dev", "test", "all"):
            for v in variants:
                m = block[sp][v]
                lines.append(
                    f"| `{v}` | {sp} | {m['n']} | {m['mae_g']} | {m['rmse_g']} | {m['mape_pct']} | {m['bias_g']} |"
                )
        lines.append("")

    _tbl("1. E2E Full-Meal Mass — Tập con ảnh có overlap KHÁC LỚP (IoM >= 0.50)", summary["e2e_full_meal_overlap_diff050"])
    _tbl("2. E2E Full-Meal Mass — Tập con ảnh có overlap BẤT KỲ (IoM >= 0.50)", summary["e2e_full_meal_overlap_any050"])
    _tbl("3. E2E Full-Meal Mass — Toàn tập", summary["e2e_full_meal"])
    _tbl("4. E2E Per-Group Mass — Toàn tập", summary["e2e_group"])
    _tbl("5. Oracle GT Full-Meal Mass — Toàn tập", summary["oracle_full_meal"])

    lines.append("## 6. Chi tiết từng ảnh E2E có chồng lấn (IoM >= 0.30)")
    lines.append("")
    lines.append("| Ảnh | Split | Cặp chồng lấn | GT bữa (g) | `C_base` | `B1_diff_050` | `B1_all_050` | `B2_drop_child_050` | `B2_drop_parent_050` |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for c in affected_cases_e2e:
        pm = c["pred_meal_by_variant"]
        gt_s = str(c["meal_gt_g"]) if c["meal_gt_g"] is not None else "—"
        if not c["has_full_meal_gt"] and c["meal_gt_g"] is not None:
            gt_s += " (meal_only)"
        pairs_s = "; ".join(c["pairs_ge_030"])
        lines.append(
            f"| `{c['file_name']}` | {c['split']} | {pairs_s} | {gt_s} | "
            f"{pm['C_base']} | {pm['B1_diff_050']} | {pm['B1_all_050']} | "
            f"{pm['B2_drop_child_050']} | {pm['B2_drop_parent_050']} |"
        )
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"DONE -> {OUT_MD} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
