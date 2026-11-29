"""
Isolated MobileSAM Pipeline Audit Experiment (Configs A -> F)
=============================================================
Strictly read-only with respect to all frozen caches (`scratch/bench_cache_v2/`)
and production code (`food_segmentation.py`, `food_volume_pipeline.py`).
All outputs are written exclusively to `scratch/exp_mobilesam_audit/`.

Configurations:
  A        : Current Web App pipeline (640x640 stretch -> MobileSAM -> GrabCut OR <2/3 -> INTER_NEAREST)
  B        : Aspect-preserving input (prefers_full_res on volume_source_image) + GrabCut OR <2/3
  C        : MobileSAM-only (aspect-preserving, NO GrabCut at <2/3; emergency fallback only if empty)
  D0 / D2  : C + bbox clipping (D0: pad=0 px; D2: pad=2% of box w/h)
  E_all / E_nonveg : C + controlled internal hole filling (<=5% mask area; E_nonveg skips side_vegetables)
  F        : Verified combination selected strictly on Dev/Val split (never on Hold-out Test)

Metrics (computed on Dev/Val, Hold-out Test, and Full 418 for both Oracle GT Box and YOLO E2E Box):
  - Micro mIoU, Macro mIoU, Micro Dice, Boundary IoU, Seg Success (IoU>=0.5), Spill > 1%
  - Mask area change: Median/P90 |dA|/A_GT, Mean signed dA/A_GT, container_in_mask (>92%) count
  - Downstream volume/mass (frozen A1-C6): MAE, RMSE, MAPE, MPE (Mass Groups & Full-Meal)
  - Isolated GPU hardware profile (GTX 1650 4GB, 2 warmup + 20 stratified images):
    P50, Mean, P95 latency (ms), Peak VRAM (MiB), CPU RAM (MiB), OOM count.
"""
import argparse
import gc
import json
import os
import random
import re
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import av  # noqa: F401
import cv2
import numpy as np
import psutil
import torch
from PIL import Image

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

import pipeline_config as pc
from eval_segmentation_benchmark import (
    coco_poly_to_mask,
    compute_mask_metrics,
    get_cpu_ram_mib,
    match_boxes_one_to_one,
)
from food_segmentation import MobileSAMSegmenter
from volume_nutrition import VolumeNutritionEstimator

MP_PATH = ROOT / "scratch" / "gt_mapping_v2_verified.json"
COCO_PATH = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\segmentation_data\annotations\instances_default.json")
FROZEN_CACHE = ROOT / "scratch" / "bench_cache_v2"
DEPTH_DIR = FROZEN_CACHE / "depth_ctx"
Z_MARKER_PATH = FROZEN_CACHE / "z_marker_cache.json"

OUT_DIR = ROOT / "scratch" / "exp_mobilesam_audit"
CFG_A_DIR = OUT_DIR / "cache_cfg_a"
CFG_B_DIR = OUT_DIR / "cache_cfg_b"
SPLIT_PATH = OUT_DIR / "split_serving_ids.json"
RESULTS_PATH = OUT_DIR / "results_a_f.json"
HW_PATH = OUT_DIR / "hw_profile_a_f.json"
REPORT_PATH = OUT_DIR / "report_a_f.md"

os.makedirs(CFG_A_DIR, exist_ok=True)
os.makedirs(CFG_B_DIR, exist_ok=True)

MIN_MASK_THR = float(pc.MOBILESAM_MIN_MASK_RATIO)  # 2/3


def norm_cls(s: str) -> str:
    return s.split("(")[0].strip().lower().replace(" ", "")


def load_targets():
    mp = json.loads(MP_PATH.read_text(encoding="utf-8"))
    inst_by_fn = defaultdict(list)
    for x in mp["instances"]:
        inst_by_fn[x["file_name"]].append(x)
    files = sorted(inst_by_fn.keys())
    return files, inst_by_fn


def image_serving_id(fn: str, insts: list) -> str:
    """Group multi-view shots of the same physical meal/serving to prevent leakage."""
    p = Path(insts[0]["image_path"])
    folder = p.parent.name
    base = re.sub(r"(\s*\(\d+\)|\s+\d+|\d+)$", "", p.stem).strip()
    gt_sig = "|".join(
        sorted(
            f"{x['short_class']}:{round(float(x['gt_weight_g']), 1) if x['gt_weight_g'] is not None else 'N'}"
            for x in insts
        )
    )
    return f"{folder}::{base}::{gt_sig}"


def build_or_load_split(files: list, inst_by_fn: dict) -> dict:
    if SPLIT_PATH.exists():
        return json.loads(SPLIT_PATH.read_text(encoding="utf-8"))

    by_serving = defaultdict(list)
    serving_dom_dt = {}
    for fn in files:
        insts = inst_by_fn[fn]
        sid = image_serving_id(fn, insts)
        by_serving[sid].append(fn)
        dts = [pc.CLASS_TO_DISH_TYPE.get(x["vietfood67_class_name"], "default") for x in insts]
        # Dominant dish_type for stratification (prioritize minority types)
        for pref in ("side_vegetables", "ingredient_small", "small_plate", "rice_bowl", "soup_bowl", "flat_plate"):
            if pref in dts:
                serving_dom_dt[sid] = pref
                break
        else:
            serving_dom_dt[sid] = dts[0]

    # Deterministic stratified ~30% Dev/Val, ~70% Hold-out Test by serving_id
    rng = random.Random(42)
    by_dt = defaultdict(list)
    for sid in sorted(by_serving.keys()):
        by_dt[serving_dom_dt[sid]].append(sid)

    dev_sids, test_sids = [], []
    for dt in sorted(by_dt.keys()):
        sids = list(by_dt[dt])
        rng.shuffle(sids)
        n_dev = max(1, int(round(len(sids) * 0.30))) if len(sids) >= 2 else 0
        dev_sids.extend(sids[:n_dev])
        test_sids.extend(sids[n_dev:])

    dev_files = sorted(fn for sid in dev_sids for fn in by_serving[sid])
    test_files = sorted(fn for sid in test_sids for fn in by_serving[sid])
    assert set(dev_files).isdisjoint(set(test_files))
    assert len(dev_files) + len(test_files) == len(files)

    split_obj = {
        "seed": 42,
        "total_images": len(files),
        "total_servings": len(by_serving),
        "dev_servings": len(dev_sids),
        "test_servings": len(test_sids),
        "dev_images": len(dev_files),
        "test_images": len(test_files),
        "dev_files": dev_files,
        "test_files": test_files,
        "serving_to_files": {k: sorted(v) for k, v in sorted(by_serving.items())},
    }
    SPLIT_PATH.write_text(json.dumps(split_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return split_obj


def clip_mask_to_bbox(mask: np.ndarray, bbox_xyxy: list, pad_frac: float = 0.0) -> np.ndarray:
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px = int(round(bw * pad_frac))
    py = int(round(bh * pad_frac))
    cx1 = max(0, int(np.floor(x1)) - px)
    cy1 = max(0, int(np.floor(y1)) - py)
    cx2 = min(w, int(np.ceil(x2)) + px)
    cy2 = min(h, int(np.ceil(y2)) + py)
    out = np.zeros_like(mask, dtype=bool)
    if cx2 > cx1 and cy2 > cy1:
        out[cy1:cy2, cx1:cx2] = mask[cy1:cy2, cx1:cx2]
    return out if out.any() else mask


def fill_controlled_holes(mask: np.ndarray, max_hole_frac: float = 0.05) -> np.ndarray:
    """Fill ONLY closed internal holes whose area <= max_hole_frac * mask_area.
    Never removes disconnected foreground components (protects multi-piece items)."""
    m_area = int(mask.sum())
    if m_area < 20:
        return mask
    u8 = mask.astype(np.uint8)
    cnts, hier = cv2.findContours(u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return mask
    max_hole_px = max(1.0, m_area * max_hole_frac)
    out = u8.copy()
    filled = False
    for idx, cnt in enumerate(cnts):
        parent = hier[0][idx][3]
        if parent >= 0:  # closed internal hole
            area = cv2.contourArea(cnt)
            if area <= max_hole_px:
                cv2.drawContours(out, [cnt], -1, 1, thickness=-1)
                filled = True
    return out.astype(bool) if filled else mask


def stage_cache_a(device: str = None):
    """Generate isolated cache for Config A (640x640 + MobileSAM + GrabCut <2/3 + INTER_NEAREST)."""
    from ultralytics.utils import ops

    files, inst_by_fn = load_targets()
    yolo_data = json.loads((FROZEN_CACHE / "yolo_detections.json").read_text(encoding="utf-8"))
    pending_a = [fn for fn in files if not (CFG_A_DIR / f"cfg_a_{Path(fn).stem}.npz").exists()]

    if not pending_a:
        print(f"[stage:cache_a] All {len(files)} Config A masks already cached.", flush=True)
        return

    print(f"[stage:cache_a] Running Config A (640x640 + MobileSAM + GrabCut <2/3 + INTER_NEAREST) on {len(pending_a)}/{len(files)} images (device={device or 'auto'})...", flush=True)
    msam = MobileSAMSegmenter(device=device)
    msam._load_model()
    predictor = msam._predictor

    def decode_boxes(seg_rgb, boxes_vol, h_vol, w_vol):
        if not boxes_vol:
            return np.zeros((0, h_vol, w_vol), dtype=bool), np.zeros((0,), dtype=bool)
        out_masks, gc_flags = [], []
        for (bx1, by1, bx2, by2) in boxes_vol:
            sx1 = int(bx1 * 640.0 / w_vol)
            sy1 = int(by1 * 640.0 / h_vol)
            sx2 = int(bx2 * 640.0 / w_vol)
            sy2 = int(by2 * 640.0 / h_vol)
            b_area = max(1.0, float((sx2 - sx1) * (sy2 - sy1)))
            with torch.inference_mode():
                pred_logits, _ = predictor.prompt_inference(
                    predictor.im,
                    bboxes=[[float(sx1), float(sy1), float(sx2), float(sy2)]],
                    multimask_output=True,
                )
                scaled_logits = ops.scale_masks(
                    pred_logits[None].float(), (640, 640), padding=False
                )[0]
                cand_masks = (
                    (scaled_logits > predictor.model.mask_threshold)
                    .cpu().numpy().astype(bool)
                )
            cands = [cand_masks[i] for i in range(cand_masks.shape[0])]
            valid = [m for m in cands if (m.sum() / b_area) >= MIN_MASK_THR]
            m640 = min(valid, key=lambda m: m.sum()) if valid else max(cands, key=lambda m: m.sum())
            used_gc = False
            if (m640.sum() / b_area) < MIN_MASK_THR:
                used_gc = True
                fb = MobileSAMSegmenter._bbox_fallback_mask(seg_rgb, (sx1, sy1, sx2, sy2))
                m640 = m640 | fb
            m_vol = cv2.resize(m640.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool)
            out_masks.append(m_vol)
            gc_flags.append(used_gc)
        return np.stack(out_masks, axis=0), np.array(gc_flags, dtype=bool)

    t0 = time.perf_counter()
    for idx, fn in enumerate(pending_a):
        stem = Path(fn).stem
        insts = inst_by_fn[fn]
        sc = np.load(DEPTH_DIR / f"scene_{stem}.npz", allow_pickle=True)
        h_vol, w_vol = int(sc["h_vol"]), int(sc["w_vol"])
        sx, sy = float(sc["sx"]), float(sc["sy"])
        sc.close()

        img_rgb = cv2.cvtColor(cv2.imread(insts[0]["image_path"]), cv2.COLOR_BGR2RGB)
        vol_rgb = cv2.resize(img_rgb, (w_vol, h_vol), interpolation=cv2.INTER_AREA) if img_rgb.shape[:2] != (h_vol, w_vol) else img_rgb
        seg_rgb = cv2.resize(vol_rgb, (640, 640))
        seg_bgr = cv2.cvtColor(seg_rgb, cv2.COLOR_RGB2BGR)

        o_boxes_vol = [
            (int(round(x["bbox_xyxy"][0] * sx)), int(round(x["bbox_xyxy"][1] * sy)),
             int(round(x["bbox_xyxy"][2] * sx)), int(round(x["bbox_xyxy"][3] * sy)))
            for x in insts
        ]
        y_preds = yolo_data[fn]["preds"]
        y_boxes_vol = [
            (int(round(p["bbox_xyxy"][0] * sx)), int(round(p["bbox_xyxy"][1] * sy)),
             int(round(p["bbox_xyxy"][2] * sx)), int(round(p["bbox_xyxy"][3] * sy)))
            for p in y_preds
        ]

        # Encode ONCE per image for both Oracle and YOLO box prompts
        predictor.reset_image()
        predictor.batch = [["in_memory.jpg"], [seg_bgr], None]
        with torch.inference_mode():
            im_tensor = predictor.preprocess([seg_bgr])
            predictor.im = im_tensor
            predictor.features = predictor.get_im_features(im_tensor)

        om, ogc = decode_boxes(seg_rgb, o_boxes_vol, h_vol, w_vol)
        ym, ygc = decode_boxes(seg_rgb, y_boxes_vol, h_vol, w_vol)
        predictor.reset_image()

        np.savez_compressed(
            CFG_A_DIR / f"cfg_a_{stem}.npz",
            oracle_masks=om, oracle_gc=ogc,
            yolo_masks=ym, yolo_gc=ygc,
        )
        if (idx + 1) % 50 == 0 or (idx + 1) == len(pending_a):
            print(f"[stage:cache_a] [{idx+1}/{len(pending_a)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    del msam, predictor
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def stage_cache_b():
    """Generate isolated cache for Config B (aspect-preserving MobileSAM + GrabCut <2/3, pure CPU)."""
    files, inst_by_fn = load_targets()
    yolo_data = json.loads((FROZEN_CACHE / "yolo_detections.json").read_text(encoding="utf-8"))
    pending_b = [fn for fn in files if not (CFG_B_DIR / f"cfg_b_{Path(fn).stem}.npz").exists()]

    if pending_b:
        print(f"[stage:cache_b] Running Config B (Aspect-preserving MobileSAM + GrabCut <2/3) on {len(pending_b)}/{len(files)} images...", flush=True)
        t0 = time.perf_counter()
        for idx, fn in enumerate(pending_b):
            stem = Path(fn).stem
            insts = inst_by_fn[fn]
            sc = np.load(DEPTH_DIR / f"scene_{stem}.npz", allow_pickle=True)
            h_vol, w_vol = int(sc["h_vol"]), int(sc["w_vol"])
            sx, sy = float(sc["sx"]), float(sc["sy"])
            sc.close()

            ms_npz = np.load(FROZEN_CACHE / f"mobilesam_{stem}.npz")
            o_c = ms_npz["oracle_cand_raw"].astype(bool)
            y_c = ms_npz["yolo_cand_raw"].astype(bool)
            ms_npz.close()

            img_rgb = None  # lazy load only if GrabCut actually triggers on this image
            vol_rgb = None

            def apply_b(masks_orig, boxes_orig):
                nonlocal img_rgb, vol_rgb
                if len(boxes_orig) == 0:
                    return np.zeros((0, h_vol, w_vol), dtype=bool), np.zeros((0,), dtype=bool)
                out_m, gc_f = [], []
                for i_b, bx in enumerate(boxes_orig):
                    m = masks_orig[i_b]
                    mv = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if m.shape[:2] != (h_vol, w_vol) else m.copy()
                    bx1, by1, bx2, by2 = int(round(bx[0]*sx)), int(round(bx[1]*sy)), int(round(bx[2]*sx)), int(round(bx[3]*sy))
                    b_area = max(1.0, float((bx2 - bx1) * (by2 - by1)))
                    used_gc = False
                    if (mv.sum() / b_area) < MIN_MASK_THR:
                        used_gc = True
                        if vol_rgb is None:
                            img_rgb = cv2.cvtColor(cv2.imread(insts[0]["image_path"]), cv2.COLOR_BGR2RGB)
                            vol_rgb = cv2.resize(img_rgb, (w_vol, h_vol), interpolation=cv2.INTER_AREA) if img_rgb.shape[:2] != (h_vol, w_vol) else img_rgb
                        fb = MobileSAMSegmenter._bbox_fallback_mask(vol_rgb, (bx1, by1, bx2, by2))
                        mv = mv | fb
                    out_m.append(mv)
                    gc_f.append(used_gc)
                return np.stack(out_m, axis=0), np.array(gc_f, dtype=bool)

            om, ogc = apply_b(o_c, [x["bbox_xyxy"] for x in insts])
            ym, ygc = apply_b(y_c, [p["bbox_xyxy"] for p in yolo_data[fn]["preds"]])
            np.savez_compressed(
                CFG_B_DIR / f"cfg_b_{stem}.npz",
                oracle_masks=om, oracle_gc=ogc,
                yolo_masks=ym, yolo_gc=ygc,
            )
            if (idx + 1) % 50 == 0 or (idx + 1) == len(pending_b):
                print(f"[stage:cache_b] [{idx+1}/{len(pending_b)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    else:
        print(f"[stage:cache_b] All {len(files)} Config B masks already cached.", flush=True)


def summarize_seg(rows: list) -> dict:
    if not rows:
        return {}
    inter_sum = sum(r["inter"] for r in rows)
    union_sum = sum(r["union"] for r in rows)
    pred_sum = sum(r["pred_area"] for r in rows)
    gt_sum = sum(r["gt_area"] for r in rows)
    micro_miou = inter_sum / union_sum if union_sum > 0 else 0.0
    micro_dice = 2.0 * inter_sum / (pred_sum + gt_sum) if (pred_sum + gt_sum) > 0 else 0.0
    by_cls = defaultdict(list)
    for r in rows:
        by_cls[r["cls"]].append(r["iou"])
    macro_miou = float(np.mean([np.mean(v) for v in by_cls.values()]))
    abs_area_chg = [abs(r["pred_area"] - r["gt_area"]) / max(1.0, r["gt_area"]) * 100.0 for r in rows]
    signed_area_chg = [(r["pred_area"] - r["gt_area"]) / max(1.0, r["gt_area"]) * 100.0 for r in rows]
    return {
        "n": len(rows),
        "micro_miou": round(micro_miou, 4),
        "macro_miou": round(macro_miou, 4),
        "micro_dice": round(micro_dice, 4),
        "mean_biou": round(float(np.mean([r["biou"] for r in rows])), 4),
        "seg_success_050_pct": round(float(np.mean([r["seg_success_050"] for r in rows])) * 100.0, 2),
        "spill_gt1pct_rate": round(float(np.mean([r["spill_outside_bbox"] > 0.01 for r in rows])) * 100.0, 2),
        "mean_spill_pct": round(float(np.mean([r["spill_outside_bbox"] for r in rows])) * 100.0, 3),
        "container_in_mask_gt92_cnt": int(sum(1 for r in rows if r["bbox_fill_ratio"] > 0.92)),
        "median_abs_area_chg_pct": round(float(np.median(abs_area_chg)), 2),
        "p90_abs_area_chg_pct": round(float(np.percentile(abs_area_chg, 90)), 2),
        "mean_signed_area_chg_pct": round(float(np.mean(signed_area_chg)), 2),
        "grabcut_triggered_cnt": int(sum(1 for r in rows if r.get("gc_used", False))),
    }


def summarize_mass(preds: list, gts: list) -> dict:
    if not preds:
        return {}
    p = np.asarray(preds, dtype=float)
    g = np.asarray(gts, dtype=float)
    valid = g > 0
    p, g = p[valid], g[valid]
    ae = np.abs(p - g)
    ape = ae / g * 100.0
    pe = (p - g) / g * 100.0
    return {
        "n": int(len(p)),
        "mae_g": round(float(np.mean(ae)), 2),
        "rmse_g": round(float(np.sqrt(np.mean((p - g) ** 2))), 2),
        "mape_pct": round(float(np.mean(ape)), 2),
        "med_ape_pct": round(float(np.median(ape)), 2),
        "mpe_pct": round(float(np.mean(pe)), 2),
        "bias_pct": round(float((np.sum(p) - np.sum(g)) / np.sum(g) * 100.0), 2),
    }


def stage_evaluate():
    files, inst_by_fn = load_targets()
    split_obj = build_or_load_split(files, inst_by_fn)
    dev_set = set(split_obj["dev_files"])
    test_set = set(split_obj["test_files"])

    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    ann_by_id = {a["id"]: a for a in coco["annotations"]}
    del coco
    yolo_data = json.loads((FROZEN_CACHE / "yolo_detections.json").read_text(encoding="utf-8"))
    z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))
    vol_est = VolumeNutritionEstimator()

    base_cfgs = ["A", "B", "C", "D0", "D2", "E_all", "E_nonveg"]

    # We evaluate A..E_nonveg first, decide F strictly from Dev/Val, then add F in same pass via pre-evaluating candidate combos!
    # Pre-evaluating all candidate F combinations cleanly on the fly avoids a second full pass while keeping selection strictly Dev/Val-only.
    cand_combos = {
        "C+D0": (True, 0.0, False, False),
        "C+D2": (True, 0.02, False, False),
        "C+E_all": (False, 0.0, True, False),
        "C+E_nonveg": (False, 0.0, True, True),
        "C+D0+E_all": (True, 0.0, True, False),
        "C+D0+E_nonveg": (True, 0.0, True, True),
        "C+D2+E_all": (True, 0.02, True, False),
        "C+D2+E_nonveg": (True, 0.02, True, True),
    }
    eval_cfgs = base_cfgs + ["C+D0+E_all", "C+D0+E_nonveg", "C+D2+E_all", "C+D2+E_nonveg"]

    # Storage per split ("dev", "test", "all") -> cfg -> accumulators
    seg_oracle = {sp: defaultdict(list) for sp in ("dev", "test", "all")}
    seg_yolo_th1 = {sp: defaultdict(list) for sp in ("dev", "test", "all")}
    mass_oracle_grp = {sp: defaultdict(lambda: ([], [])) for sp in ("dev", "test", "all")}
    mass_oracle_meal = {sp: defaultdict(lambda: ([], [])) for sp in ("dev", "test", "all")}
    mass_e2e_grp = {sp: defaultdict(lambda: ([], [])) for sp in ("dev", "test", "all")}
    mass_e2e_meal = {sp: defaultdict(lambda: ([], [])) for sp in ("dev", "test", "all")}

    print(f"[stage:eval] Evaluating {len(eval_cfgs)} configs across {len(files)} images (Dev={len(dev_set)}, Test={len(test_set)})...", flush=True)
    t0 = time.perf_counter()

    for idx_fn, fn in enumerate(files):
        stem = Path(fn).stem
        insts = inst_by_fn[fn]
        sp_tag = "dev" if fn in dev_set else "test"
        h_orig, w_orig = int(insts[0]["height"]), int(insts[0]["width"])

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

        # Rasterize GT masks at volume resolution (h_vol, w_vol) — consistent with volume_source_image
        gt_masks_vol = []
        o_boxes_vol = []
        o_dts = []
        for x in insts:
            g_full = coco_poly_to_mask(ann_by_id[x["annotation_id"]]["segmentation"], h_orig, w_orig)
            g_vol = cv2.resize(g_full.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if g_full.shape[:2] != (h_vol, w_vol) else g_full
            gt_masks_vol.append(g_vol)
            bx1, by1, bx2, by2 = x["bbox_xyxy"]
            o_boxes_vol.append([bx1 * sx, by1 * sy, bx2 * sx, by2 * sy])
            o_dts.append(pc.CLASS_TO_DISH_TYPE.get(x["vietfood67_class_name"], "default"))

        y_preds = yolo_data[fn]["preds"]
        y_boxes_vol = [[p["bbox_xyxy"][0]*sx, p["bbox_xyxy"][1]*sy, p["bbox_xyxy"][2]*sx, p["bbox_xyxy"][3]*sy] for p in y_preds]
        y_dts = [pc.CLASS_TO_DISH_TYPE.get(p["class_name"], "default") for p in y_preds]

        # Match YOLO to GT (exact same 1-to-1 matching as run_3sam_benchmark_v2_418.py)
        y_norm = [{**p, "short_class": norm_cls(p["short_class"])} for p in y_preds]
        g_norm = [{**g, "short_class": norm_cls(g["short_class"])} for g in insts]
        awr_m, rem_p1, rem_g1 = match_boxes_one_to_one(y_norm, g_norm, iou_thr=0.5, require_same_class=True)
        sub_agn, _, _ = match_boxes_one_to_one(
            [y_norm[i] for i in rem_p1], [g_norm[j] for j in rem_g1], iou_thr=0.5, require_same_class=False
        )
        all_matches = list(awr_m) + [(rem_p1[sp], rem_g1[sg], iou) for sp, sg, iou in sub_agn]
        pred_for_gt = {gi: pi for pi, gi, _ in all_matches}

        # Load A, B, C masks at (h_vol, w_vol)
        da = np.load(CFG_A_DIR / f"cfg_a_{stem}.npz")
        db = np.load(CFG_B_DIR / f"cfg_b_{stem}.npz")
        dc = np.load(FROZEN_CACHE / f"mobilesam_{stem}.npz")

        def resize_stack(arr):
            if len(arr) == 0:
                return []
            res = []
            for i in range(len(arr)):
                m = arr[i].astype(bool)
                if m.shape[:2] != (h_vol, w_vol):
                    m = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool)
                res.append(m)
            return res

        o_A, o_A_gc = resize_stack(da["oracle_masks"]), da["oracle_gc"].astype(bool).tolist()
        y_A, y_A_gc = resize_stack(da["yolo_masks"]), da["yolo_gc"].astype(bool).tolist()
        o_B, o_B_gc = resize_stack(db["oracle_masks"]), db["oracle_gc"].astype(bool).tolist()
        y_B, y_B_gc = resize_stack(db["yolo_masks"]), db["yolo_gc"].astype(bool).tolist()
        o_C = resize_stack(dc["oracle_cand_raw"])
        y_C = resize_stack(dc["yolo_cand_raw"])
        da.close(); db.close(); dc.close()

        def build_variants(base_list, boxes_list, dts_list, m_a, gc_a, m_b, gc_b):
            n = len(boxes_list)
            out = {
                "A": (m_a, gc_a),
                "B": (m_b, gc_b),
                "C": (base_list, [False] * n),
            }
            d0 = [clip_mask_to_bbox(base_list[i], boxes_list[i], 0.0) for i in range(n)]
            d2 = [clip_mask_to_bbox(base_list[i], boxes_list[i], 0.02) for i in range(n)]
            ea = [fill_controlled_holes(base_list[i], 0.05) for i in range(n)]
            en = [fill_controlled_holes(base_list[i], 0.05) if dts_list[i] != "side_vegetables" else base_list[i] for i in range(n)]
            out["D0"] = (d0, [False] * n)
            out["D2"] = (d2, [False] * n)
            out["E_all"] = (ea, [False] * n)
            out["E_nonveg"] = (en, [False] * n)
            out["C+D0+E_all"] = ([fill_controlled_holes(d0[i], 0.05) for i in range(n)], [False] * n)
            out["C+D0+E_nonveg"] = ([fill_controlled_holes(d0[i], 0.05) if dts_list[i] != "side_vegetables" else d0[i] for i in range(n)], [False] * n)
            out["C+D2+E_all"] = ([fill_controlled_holes(d2[i], 0.05) for i in range(n)], [False] * n)
            out["C+D2+E_nonveg"] = ([fill_controlled_holes(d2[i], 0.05) if dts_list[i] != "side_vegetables" else d2[i] for i in range(n)], [False] * n)
            return out

        o_vars = build_variants(o_C, o_boxes_vol, o_dts, o_A, o_A_gc, o_B, o_B_gc)
        y_vars = build_variants(y_C, y_boxes_vol, y_dts, y_A, y_A_gc, y_B, y_B_gc)

        scene_cls_o = [x["vietfood67_class_name"] for x in insts]
        scene_cls_y = [p["class_name"] for p in y_preds]

        # Precompute baseline C under_2_3 flag on each GT instance so we can slice by <2/3 subset
        c_under_2_3 = []
        for gi in range(len(insts)):
            bx = o_boxes_vol[gi]
            ba = max(1.0, (bx[2] - bx[0]) * (bx[3] - bx[1]))
            c_under_2_3.append(float(o_C[gi].sum()) / ba < MIN_MASK_THR)

        # Precompute GT distance transform & boundary ONCE per GT instance (exact Boundary IoU match)
        gt_boundary_cache = []
        diag_vol = float(np.hypot(h_vol, w_vol))
        d_biou = max(3, int(np.floor(0.005 * diag_vol)))
        for gi in range(len(insts)):
            gm = gt_masks_vol[gi]
            g_area = int(gm.sum())
            if g_area > 0:
                g_dist = cv2.distanceTransform(gm.astype(np.uint8), cv2.DIST_L2, 3)
                g_bnd = gm & (g_dist <= d_biou)
            else:
                g_bnd = None
            gt_boundary_cache.append((g_area, g_bnd))

        def fast_mask_metrics(pm: np.ndarray, gi: int, bbox_xyxy: list) -> dict:
            gm = gt_masks_vol[gi]
            g_area, g_bnd = gt_boundary_cache[gi]
            p_area = int(pm.sum())
            inter = int((pm & gm).sum())
            union = int(p_area + g_area - inter)
            iou = float(inter / union) if union > 0 else 0.0
            dice = float(2.0 * inter / (p_area + g_area)) if (p_area + g_area) > 0 else 0.0
            if g_area > 0 and p_area > 0 and g_bnd is not None:
                p_dist = cv2.distanceTransform(pm.astype(np.uint8), cv2.DIST_L2, 3)
                p_bnd = pm & (p_dist <= d_biou)
                b_inter = int((g_bnd & p_bnd).sum())
                b_union = int(g_bnd.sum()) + int(p_bnd.sum()) - b_inter
                biou = float(b_inter / b_union) if b_union > 0 else 0.0
            else:
                biou = 0.0
            x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_vol, x2), min(h_vol, y2)
            b_area = max(1.0, float((x2 - x1) * (y2 - y1)))
            bbox_ratio = float(p_area / b_area)
            in_box = int(pm[y1:y2, x1:x2].sum()) if (x2 > x1 and y2 > y1) else 0
            spill = float((p_area - in_box) / p_area) if p_area > 0 else 0.0
            return {
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "biou": round(biou, 4),
                "inter": inter,
                "union": union,
                "pred_area": p_area,
                "gt_area": g_area,
                "bbox_fill_ratio": round(bbox_ratio, 4),
                "seg_success_050": bool(iou >= 0.5),
                "spill_outside_bbox": round(spill, 4),
            }

        # Deduplicate identical masks across configs (exact bit-for-bit memoization per instance)
        o_metric_memo = [{} for _ in range(len(insts))]
        o_mass_memo = [{} for _ in range(len(insts))]
        y_metric_memo = [{} for _ in range(len(y_preds))]
        y_mass_memo = [{} for _ in range(len(y_preds))]

        def mask_key(m: np.ndarray) -> bytes:
            return hash(m.tobytes())

        for cfg in eval_cfgs:
            om_list, ogc_list = o_vars[cfg]
            ym_list, ygc_list = y_vars[cfg]

            # 1. Oracle segmentation metrics + downstream volume
            o_masses = []
            for gi, inst in enumerate(insts):
                pm = om_list[gi]
                mk = mask_key(pm)
                if mk not in o_metric_memo[gi]:
                    o_metric_memo[gi][mk] = fast_mask_metrics(pm, gi, o_boxes_vol[gi])
                md = dict(o_metric_memo[gi][mk])
                md["cls"] = inst["short_class"]
                md["dish_type"] = o_dts[gi]
                md["c_under_2_3"] = c_under_2_3[gi]
                md["gc_used"] = bool(ogc_list[gi])
                seg_oracle[sp_tag][cfg].append(md)
                seg_oracle["all"][cfg].append(md)

                if mk not in o_mass_memo[gi]:
                    bv = tuple(int(round(v)) for v in o_boxes_vol[gi])
                    e = vol_est.estimate(
                        depth_map_mm=depth_mm, food_mask=pm, class_name=inst["vietfood67_class_name"],
                        mm_per_pixel=mm_px, scale_source=scale_src, bbox=bv,
                        K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls_o,
                    )
                    o_mass_memo[gi][mk] = e.mass_g
                o_masses.append(o_mass_memo[gi][mk])

            # 2. YOLO E2E segmentation metrics (TH1 matched) + downstream volume
            for pi, gi, _ in awr_m:
                pm = ym_list[pi]
                mk = mask_key(pm)
                if mk not in y_metric_memo[pi]:
                    y_metric_memo[pi][mk] = fast_mask_metrics(pm, gi, y_boxes_vol[pi])
                md = dict(y_metric_memo[pi][mk])
                md["cls"] = insts[gi]["short_class"]
                md["dish_type"] = o_dts[gi]
                md["gc_used"] = bool(ygc_list[pi])
                seg_yolo_th1[sp_tag][cfg].append(md)
                seg_yolo_th1["all"][cfg].append(md)

            y_masses = []
            for pi, p in enumerate(y_preds):
                pm = ym_list[pi]
                mk = mask_key(pm)
                if mk not in y_mass_memo[pi]:
                    bv = tuple(int(round(v)) for v in y_boxes_vol[pi])
                    e = vol_est.estimate(
                        depth_map_mm=depth_mm, food_mask=pm, class_name=p["class_name"],
                        mm_per_pixel=mm_px, scale_source=scale_src, bbox=bv,
                        K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls_y,
                    )
                    y_mass_memo[pi][mk] = e.mass_g
                y_masses.append(y_mass_memo[pi][mk])

            # 3. Aggregate groups & meals (exact same rules as run_3sam_benchmark_v2_418.py)
            grouped = defaultdict(list)
            meal_gt = 0.0
            meal_o_pr = 0.0
            complete, has_m_only = True, False
            for gi, inst in enumerate(insts):
                stt = inst["mapping_status"]
                if stt == "exact_1to1" and inst["gt_weight_g"] is not None:
                    gt_w = float(inst["gt_weight_g"])
                    meal_gt += gt_w
                    meal_o_pr += o_masses[gi]
                    for tg in (sp_tag, "all"):
                        mass_oracle_grp[tg][cfg][0].append(o_masses[gi])
                        mass_oracle_grp[tg][cfg][1].append(gt_w)
                        if gi in pred_for_gt:
                            mass_e2e_grp[tg][cfg][0].append(y_masses[pred_for_gt[gi]])
                            mass_e2e_grp[tg][cfg][1].append(gt_w)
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
                pr_o = sum(o_masses[i] for i in gis)
                meal_gt += gt_w
                meal_o_pr += pr_o
                for tg in (sp_tag, "all"):
                    mass_oracle_grp[tg][cfg][0].append(pr_o)
                    mass_oracle_grp[tg][cfg][1].append(gt_w)
                    if all(i in pred_for_gt for i in gis):
                        mass_e2e_grp[tg][cfg][0].append(sum(y_masses[pred_for_gt[i]] for i in gis))
                        mass_e2e_grp[tg][cfg][1].append(gt_w)
            if complete and not has_m_only and meal_gt > 0:
                meal_y_pr = sum(y_masses)
                for tg in (sp_tag, "all"):
                    mass_oracle_meal[tg][cfg][0].append(meal_o_pr)
                    mass_oracle_meal[tg][cfg][1].append(meal_gt)
                    mass_e2e_meal[tg][cfg][0].append(meal_y_pr)
                    mass_e2e_meal[tg][cfg][1].append(meal_gt)

        if (idx_fn + 1) % 75 == 0 or (idx_fn + 1) == len(files):
            print(f"[stage:eval] [{idx_fn+1}/{len(files)}] elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    # Select F strictly from Dev/Val split!
    def dev_score(cfg):
        so = summarize_seg(seg_oracle["dev"][cfg])
        sy = summarize_seg(seg_yolo_th1["dev"][cfg])
        mo = summarize_mass(*mass_oracle_grp["dev"][cfg])
        me = summarize_mass(*mass_e2e_grp["dev"][cfg])
        return so, sy, mo, me

    so_c, sy_c, mo_c, me_c = dev_score("C")
    # Pick best D on Dev/Val (must improve or match BOTH Oracle & YOLO mIoU without worsening MAE > 0.3 g)
    best_d = None
    for d_cand in ("D0", "D2"):
        so_d, sy_d, mo_d, me_d = dev_score(d_cand)
        if (so_d["micro_miou"] >= so_c["micro_miou"] and sy_d["micro_miou"] >= sy_c["micro_miou"]
                and mo_d["mae_g"] <= mo_c["mae_g"] + 0.3 and me_d["mae_g"] <= me_c["mae_g"] + 0.3):
            if best_d is None or sy_d["micro_miou"] > dev_score(best_d)[1]["micro_miou"]:
                best_d = d_cand

    best_e = None
    for e_cand in ("E_all", "E_nonveg"):
        so_e, sy_e, mo_e, me_e = dev_score(e_cand)
        if (so_e["micro_miou"] >= so_c["micro_miou"] and sy_e["micro_miou"] >= sy_c["micro_miou"]
                and mo_e["mae_g"] <= mo_c["mae_g"] + 0.3 and me_e["mae_g"] <= me_c["mae_g"] + 0.3):
            if best_e is None or so_e["micro_miou"] > dev_score(best_e)[0]["micro_miou"]:
                best_e = e_cand

    if best_d and best_e:
        f_key = f"C+{best_d}+{best_e}"
    elif best_d:
        f_key = best_d
    elif best_e:
        f_key = best_e
    else:
        f_key = "C"

    print(f"[stage:eval] Dev/Val-selected F configuration: {f_key} (best_d={best_d}, best_e={best_e})", flush=True)

    # Assemble full structured results JSON
    out_summary = {
        "split": {k: split_obj[k] for k in ("seed", "total_images", "total_servings", "dev_servings", "test_servings", "dev_images", "test_images")},
        "selected_F_from_dev_only": {"F_key": f_key, "best_d": best_d, "best_e": best_e},
        "metrics": {},
    }
    for sp in ("dev", "test", "all"):
        out_summary["metrics"][sp] = {}
        for cfg in eval_cfgs:
            o_rows = seg_oracle[sp][cfg]
            u23_rows = [r for r in o_rows if r["c_under_2_3"]]
            by_dt_rows = defaultdict(list)
            for r in o_rows:
                by_dt_rows[r["dish_type"]].append(r)
            out_summary["metrics"][sp][cfg] = {
                "oracle_seg": summarize_seg(o_rows),
                "oracle_seg_under_2_3_subset": summarize_seg(u23_rows),
                "oracle_seg_by_dish_type": {dt: summarize_seg(rs) for dt, rs in sorted(by_dt_rows.items())},
                "yolo_th1_seg": summarize_seg(seg_yolo_th1[sp][cfg]),
                "oracle_mass_groups": summarize_mass(*mass_oracle_grp[sp][cfg]),
                "oracle_mass_full_meal": summarize_mass(*mass_oracle_meal[sp][cfg]),
                "e2e_mass_groups": summarize_mass(*mass_e2e_grp[sp][cfg]),
                "e2e_mass_full_meal": summarize_mass(*mass_e2e_meal[sp][cfg]),
            }

    RESULTS_PATH.write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage:eval] Saved full metrics to {RESULTS_PATH}", flush=True)


def stage_hw_profile(device: str = None):
    """Live isolated Latency & Peak Memory profiling across Configs A..F (2 warmup + 20 stratified images)."""
    from ultralytics.utils import ops

    files, inst_by_fn = load_targets()
    res_data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    f_key = res_data["selected_F_from_dev_only"]["F_key"]

    # Pick 22 stratified images across aspect ratios (2 warmup + 20 timed)
    indices = np.linspace(0, len(files) - 1, 22, dtype=int)
    selected = [files[i] for i in indices]

    use_cuda = (device != "cpu") and torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else "CPU (CUDA unavailable or occupied)"
    print(f"[stage:hw] Profiling A, B, C, D0, D2, E_all, E_nonveg, F({f_key}) on {gpu_name} (2 warmup + 20 imgs)...", flush=True)

    msam = MobileSAMSegmenter(device="cuda" if use_cuda else "cpu")
    msam._load_model()
    predictor = msam._predictor

    cfgs_to_time = ["A", "B", "C", "D0", "D2", "E_all", "E_nonveg"]
    if f_key not in cfgs_to_time:
        cfgs_to_time.append(f_key)

    # Preload 22 volume_source images & boxes so disk I/O is excluded
    samples = []
    for fn in selected:
        insts = inst_by_fn[fn]
        sc = np.load(DEPTH_DIR / f"scene_{Path(fn).stem}.npz", allow_pickle=True)
        h_vol, w_vol = int(sc["h_vol"]), int(sc["w_vol"])
        sx, sy = float(sc["sx"]), float(sc["sy"])
        sc.close()
        img_rgb = cv2.cvtColor(cv2.imread(insts[0]["image_path"]), cv2.COLOR_BGR2RGB)
        vol_rgb = cv2.resize(img_rgb, (w_vol, h_vol), interpolation=cv2.INTER_AREA) if img_rgb.shape[:2] != (h_vol, w_vol) else img_rgb
        boxes_vol = [
            (int(round(x["bbox_xyxy"][0]*sx)), int(round(x["bbox_xyxy"][1]*sy)),
             int(round(x["bbox_xyxy"][2]*sx)), int(round(x["bbox_xyxy"][3]*sy)))
            for x in insts
        ]
        dts = [pc.CLASS_TO_DISH_TYPE.get(x["vietfood67_class_name"], "default") for x in insts]
        samples.append((fn, vol_rgb, boxes_vol, dts))

    hw_out = {"gpu_name": gpu_name, "n_timed_images": 20, "configs": {}}

    for cfg in cfgs_to_time:
        lat_ms, vrams, rams = [], [], []
        ooms = 0
        for i_s, (fn, vol_rgb, boxes_vol, dts) in enumerate(samples):
            h_vol, w_vol = vol_rgb.shape[:2]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            try:
                if cfg == "A":
                    seg_rgb = cv2.resize(vol_rgb, (640, 640))
                    seg_bgr = cv2.cvtColor(seg_rgb, cv2.COLOR_RGB2BGR)
                    in_h, in_w = 640, 640
                    in_boxes = [
                        (int(b[0]*640.0/w_vol), int(b[1]*640.0/h_vol), int(b[2]*640.0/w_vol), int(b[3]*640.0/h_vol))
                        for b in boxes_vol
                    ]
                else:
                    seg_rgb = vol_rgb
                    seg_bgr = cv2.cvtColor(vol_rgb, cv2.COLOR_RGB2BGR)
                    in_h, in_w = h_vol, w_vol
                    in_boxes = boxes_vol

                predictor.reset_image()
                predictor.batch = [["in_memory.jpg"], [seg_bgr], None]
                with torch.inference_mode():
                    im_tensor = predictor.preprocess([seg_bgr])
                    predictor.im = im_tensor
                    predictor.features = predictor.get_im_features(im_tensor)

                for bi, b in enumerate(in_boxes):
                    b_area = max(1.0, float((b[2] - b[0]) * (b[3] - b[1])))
                    with torch.inference_mode():
                        pred_logits, _ = predictor.prompt_inference(
                            predictor.im,
                            bboxes=[[float(b[0]), float(b[1]), float(b[2]), float(b[3])]],
                            multimask_output=True,
                        )
                        scaled_logits = ops.scale_masks(
                            pred_logits[None].float(), (in_h, in_w), padding=False
                        )[0]
                        cand_masks = (
                            (scaled_logits > predictor.model.mask_threshold)
                            .cpu().numpy().astype(bool)
                        )
                    cands = [cand_masks[k] for k in range(cand_masks.shape[0])]
                    valid = [m for m in cands if (m.sum() / b_area) >= MIN_MASK_THR]
                    m = min(valid, key=lambda x: x.sum()) if valid else max(cands, key=lambda x: x.sum())

                    if cfg in ("A", "B") and (m.sum() / b_area) < MIN_MASK_THR:
                        fb = MobileSAMSegmenter._bbox_fallback_mask(seg_rgb, b)
                        m = m | fb
                    if cfg == "A":
                        m = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool)

                    if "D0" in cfg:
                        m = clip_mask_to_bbox(m, boxes_vol[bi], 0.0)
                    elif "D2" in cfg:
                        m = clip_mask_to_bbox(m, boxes_vol[bi], 0.02)
                    if "E_all" in cfg:
                        m = fill_controlled_holes(m, 0.05)
                    elif "E_nonveg" in cfg and dts[bi] != "side_vegetables":
                        m = fill_controlled_holes(m, 0.05)

                predictor.reset_image()
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = (time.perf_counter() - t0) * 1000.0
                vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
                ram = get_cpu_ram_mib()
                if i_s >= 2:
                    lat_ms.append(elapsed)
                    vrams.append(vram)
                    rams.append(ram)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    ooms += 1
                    torch.cuda.empty_cache()
                else:
                    raise

        hw_out["configs"][cfg] = {
            "p50_ms": round(float(np.median(lat_ms)), 1),
            "mean_ms": round(float(np.mean(lat_ms)), 1),
            "p95_ms": round(float(np.percentile(lat_ms, 95)), 1),
            "peak_vram_mib": round(float(max(vrams)), 1) if vrams else 0.0,
            "mean_cpu_ram_mib": round(float(np.mean(rams)), 1) if rams else 0.0,
            "oom_count": ooms,
        }
        print(f"  [{cfg:14s}] P50={hw_out['configs'][cfg]['p50_ms']:6.1f}ms | Mean={hw_out['configs'][cfg]['mean_ms']:6.1f}ms | P95={hw_out['configs'][cfg]['p95_ms']:6.1f}ms | PeakVRAM={hw_out['configs'][cfg]['peak_vram_mib']:5.1f}MiB | OOM={ooms}", flush=True)

    HW_PATH.write_text(json.dumps(hw_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage:hw] Saved hardware profile to {HW_PATH}", flush=True)


def stage_report():
    res = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    hw = json.loads(HW_PATH.read_text(encoding="utf-8"))
    sp_info = res["split"]
    sel_f = res["selected_F_from_dev_only"]
    f_key = sel_f["F_key"]

    show_cfgs = ["A", "B", "C", "D0", "D2", "E_all", "E_nonveg"]
    if f_key not in show_cfgs:
        show_cfgs.append(f_key)

    lines = [
        "# Báo cáo Thực nghiệm Độc lập A–F: Kiểm toán Pipeline MobileSAM",
        "",
        "> **Tính độc lập & chống rò rỉ dữ liệu:**",
        f"> - Toàn bộ `418` ảnh được chia theo **`serving_id` (`{sp_info['total_servings']}` phiên chụp độc lập, `seed={sp_info['seed']}`)**: **`Dev/Val`** = `{sp_info['dev_servings']}` phiên (`{sp_info['dev_images']}` ảnh), **`Hold-out Test`** = `{sp_info['test_servings']}` phiên (`{sp_info['test_images']}` ảnh).",
        f"> - Cấu hình kết hợp **`F`** được chọn **duy nhất từ `Dev/Val`**: **`F = {f_key}`** (`best_d={sel_f['best_d']}`, `best_e={sel_f['best_e']}`).",
        "> - Cache đóng băng `scratch/bench_cache_v2/` chỉ được đọc, không ghi đè bất kỳ tệp nào.",
        "",
    ]

    for sp_label, sp_key in [("Hold-out Test (Đánh giá không rò rỉ)", "test"), ("Dev/Val (Chọn cấu hình F)", "dev"), ("Toàn tập 418 ảnh (Đối chiếu Benchmark v2)", "all")]:
        lines.append(f"## {sp_label}")
        lines.append("")
        lines.append("### 1. Chất lượng Phân đoạn (Oracle GT Box & YOLO TH1) + Biến thiên Diện tích")
        lines.append("| Cấu hình | Oracle Micro mIoU ↑ | Macro mIoU ↑ | Micro Dice ↑ | Boundary IoU ↑ | IoU≥0.5 ↑ | Spill>1% ↓ | `>92%` box ↓ | GrabCut fires | Med `|ΔA|/A` ↓ | P90 `|ΔA|/A` ↓ | YOLO TH1 mIoU ↑ |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for cfg in show_cfgs:
            m = res["metrics"][sp_key][cfg]
            so, sy = m["oracle_seg"], m["yolo_th1_seg"]
            tag = f"**{cfg} (=F)**" if cfg == f_key else cfg
            lines.append(
                f"| {tag} | `{so['micro_miou']:.4f}` | `{so['macro_miou']:.4f}` | `{so['micro_dice']:.4f}` | `{so['mean_biou']:.4f}` | "
                f"`{so['seg_success_050_pct']:.1f}%` | `{so['spill_gt1pct_rate']:.1f}%` | `{so['container_in_mask_gt92_cnt']}` | `{so['grabcut_triggered_cnt']}` | "
                f"`{so['median_abs_area_chg_pct']:.2f}%` | `{so['p90_abs_area_chg_pct']:.2f}%` | `{sy['micro_miou']:.4f}` |"
            )
        lines.append("")
        lines.append("### 2. Tác động Khối lượng Hạ nguồn (`A1–C6`, Oracle & End-to-End YOLO)")
        lines.append("| Cấu hình | Oracle Grp MAE (g) ↓ | RMSE (g) ↓ | MAPE (%) ↓ | Oracle Full-Meal MAE/MAPE | E2E Grp MAE (g) ↓ | RMSE (g) ↓ | MAPE (%) ↓ | E2E Full-Meal MAE/MAPE |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for cfg in show_cfgs:
            m = res["metrics"][sp_key][cfg]
            og, om = m["oracle_mass_groups"], m["oracle_mass_full_meal"]
            eg, em = m["e2e_mass_groups"], m["e2e_mass_full_meal"]
            tag = f"**{cfg} (=F)**" if cfg == f_key else cfg
            lines.append(
                f"| {tag} | `{og['mae_g']:.2f}` | `{og['rmse_g']:.2f}` | `{og['mape_pct']:.2f}%` | `{om['mae_g']:.2f}g / {om['mape_pct']:.2f}%` | "
                f"`{eg['mae_g']:.2f}` | `{eg['rmse_g']:.2f}` | `{eg['mape_pct']:.2f}%` | `{em['mae_g']:.2f}g / {em['mape_pct']:.2f}%` |"
            )
        lines.append("")

    # Under 2/3 subset & Per-dish-type breakdown on Hold-out Test
    lines.append("## Phân rã trên nhóm `< 2/3` bbox và theo `dish_type` (Hold-out Test)")
    lines.append("| Cấu hình | Nhóm `< 2/3` mIoU ↑ | Nhóm `< 2/3` BIoU ↑ | `small_plate` mIoU | `side_vegetables` mIoU | `flat_plate` mIoU | `soup_bowl` mIoU | `ingredient_small` mIoU |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cfg in show_cfgs:
        m = res["metrics"]["test"][cfg]
        u = m["oracle_seg_under_2_3_subset"]
        dts = m["oracle_seg_by_dish_type"]
        def _g(k): return f"`{dts[k]['micro_miou']:.4f}`" if k in dts else "—"
        tag = f"**{cfg} (=F)**" if cfg == f_key else cfg
        lines.append(
            f"| {tag} | `{u['micro_miou']:.4f}` | `{u['mean_biou']:.4f}` | {_g('small_plate')} | {_g('side_vegetables')} | {_g('flat_plate')} | {_g('soup_bowl')} | {_g('ingredient_small')} |"
        )
    lines.append("")

    # Hardware profile
    lines.append(f"## Hiệu năng Phần cứng Cô lập (`{hw['gpu_name']}`, `2` warm-up + `{hw['n_timed_images']}` ảnh phân tầng)")
    lines.append("| Cấu hình | P50 Latency (ms) ↓ | Mean Latency (ms) ↓ | P95 Latency (ms) ↓ | Peak GPU VRAM (MiB) ↓ | Mean CPU RAM (MiB) | OOM |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for cfg, h in hw["configs"].items():
        tag = f"**{cfg} (=F)**" if cfg == f_key else cfg
        lines.append(
            f"| {tag} | `{h['p50_ms']:.1f}` | `{h['mean_ms']:.1f}` | `{h['p95_ms']:.1f}` | `{h['peak_vram_mib']:.1f}` | `{h['mean_cpu_ram_mib']:.1f}` | `{h['oom_count']}` |"
        )

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[stage:report] Wrote report to {REPORT_PATH}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["cache_a", "cache_b", "cache", "eval", "hw", "report", "all"], default="all")
    parser.add_argument("--device", default=None, help="Override device for cache_a (e.g. 'cpu' or 'cuda')")
    args = parser.parse_args()
    if args.stage in ("cache_a", "cache", "all"):
        stage_cache_a(device=args.device)
    if args.stage in ("cache_b", "cache", "all"):
        stage_cache_b()
    if args.stage in ("eval", "all"):
        stage_evaluate()
    if args.stage in ("hw", "all"):
        stage_hw_profile(device=args.device)
    if args.stage in ("report", "all"):
        stage_report()


if __name__ == "__main__":
    main()
