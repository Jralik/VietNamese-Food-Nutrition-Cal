"""
Unified 3-Model Segmentation & Downstream Portion Benchmark on 418 Images / 552 Instances / 55 Classes:
  1. MobileSAM (TinyViT)       — already cached in scratch/bench_cache_v2/mobilesam_*.npz + mobilesam_meta.json
  2. SAM 2.1   (Hiera-Small)   — --stage sam2 (isolated process, resumable per image)
  3. FoodSAM   (AMG + SETR)    — --stage foodsam (isolated FoodSAM env subprocesses, resumable per image)
  4. Report & Figure 10        — --stage report (Oracle Box, Per-Morphology, YOLO E2E, Hardware, Downstream Mass)

Usage:
  .venv\\Scripts\\python.exe scratch/run_3sam_benchmark_v2_418.py --stage sam2
  .venv\\Scripts\\python.exe scratch/run_3sam_benchmark_v2_418.py --stage foodsam
  .venv\\Scripts\\python.exe scratch/run_3sam_benchmark_v2_418.py --stage report
"""
import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

MP_PATH = ROOT / "scratch" / "gt_mapping_v2_verified.json"
COCO_PATH = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\segmentation_data\annotations\instances_default.json")
CACHE_DIR = ROOT / "scratch" / "bench_cache_v2"
DEPTH_DIR = CACHE_DIR / "depth_ctx"
Z_MARKER_PATH = CACHE_DIR / "z_marker_cache.json"
FIG_DIR = ROOT / "results" / "thesis_figures_v2"
ARTIFACT_DIR = Path(r"C:\Users\huynh\.gemini\antigravity\brain\c0224c8e-e00c-45d5-bd8d-70ec03b619ce")
OUT_JSON = CACHE_DIR / "segmentation_3models_418.json"
os.makedirs(FIG_DIR, exist_ok=True)


def norm_cls(s: str) -> str:
    return s.split("(")[0].strip().lower().replace(" ", "")


def load_v2_targets():
    mp = json.loads(MP_PATH.read_text(encoding="utf-8"))
    inst_by_file = defaultdict(list)
    for x in mp["instances"]:
        inst_by_file[x["file_name"]].append(x)
    target_files = sorted(inst_by_file.keys())
    return target_files, inst_by_file


def stage_sam2_v2():
    import torch
    from eval_segmentation_benchmark import get_cpu_ram_mib
    from food_segmentation import SAM2Segmenter, erode_boundary

    target_files, inst_by_file = load_v2_targets()
    yolo_data = json.loads((CACHE_DIR / "yolo_detections.json").read_text(encoding="utf-8"))
    meta_path = CACHE_DIR / "sam2_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    pending = [fn for fn in target_files if not (fn in meta and (CACHE_DIR / f"sam2_{Path(fn).stem}.npz").exists())]
    if not pending:
        print(f"[stage:sam2] All {len(target_files)} images already cached.")
        return

    print(f"[stage:sam2] Loading SAM 2.1 (Hiera-Small) for {len(pending)}/{len(target_files)} pending images...", flush=True)
    sam2_seg = SAM2Segmenter()
    sam2_seg._load_model()
    predictor = sam2_seg._predictor
    device = sam2_seg.device

    def run_boxes(image_rgb, boxes_xyxy):
        h_orig, w_orig = image_rgb.shape[:2]
        if not boxes_xyxy:
            return {
                "raw_masks": np.zeros((0, h_orig, w_orig), dtype=bool),
                "cand_raw_masks": np.zeros((0, h_orig, w_orig), dtype=bool),
                "timing_ms": {"preprocess": 0.0, "encode": 0.0, "decode": 0.0, "postprocess": 0.0, "total": 0.0},
                "peak_vram_mib": 0.0,
                "cpu_ram_mib": get_cpu_ram_mib(),
                "oom": False,
            }
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        max_dim = 1024
        if max(h_orig, w_orig) > max_dim:
            scale_sam = max_dim / float(max(h_orig, w_orig))
            w_sam, h_sam = int(round(w_orig * scale_sam)), int(round(h_orig * scale_sam))
            image_sam = cv2.resize(image_rgb, (w_sam, h_sam))
        else:
            scale_sam = 1.0
            image_sam = image_rgb
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_pre = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        with torch.inference_mode():
            predictor.set_image(image_sam)
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_enc = (time.perf_counter() - t0) * 1000.0

        low_res = []
        t_dec = 0.0
        for bbox in boxes_xyxy:
            x1, y1, x2, y2 = bbox
            sbx1, sby1 = x1 * scale_sam, y1 * scale_sam
            sbx2, sby2 = x2 * scale_sam, y2 * scale_sam
            s_area = max(1.0, float((sbx2 - sbx1) * (sby2 - sby1)))
            t0 = time.perf_counter()
            with torch.inference_mode():
                masks_pred, scores, _ = predictor.predict(
                    box=np.array([[sbx1, sby1, sbx2, sby2]]),
                    multimask_output=True,
                )
            if device == "cuda" and torch.cuda.is_available():
                torch.cuda.synchronize()
            t_dec += (time.perf_counter() - t0) * 1000.0
            low_res.append((masks_pred, scores, s_area))

        t0 = time.perf_counter()
        raw_masks, cand_raw_masks = [], []
        for masks_pred, scores, s_area in low_res:
            cand_bool = [m.astype(bool) for m in masks_pred]
            best_idx = int(np.argmax(scores))
            raw_small = cand_bool[best_idx]
            raw_full = (
                cv2.resize(raw_small.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
                if scale_sam != 1.0 else raw_small.copy()
            )
            raw_masks.append(raw_full)

            valid_cands = [m for m in cand_bool if (m.sum() / s_area) >= sam2_seg.min_mask_threshold]
            post_small = min(valid_cands, key=lambda m: m.sum()) if valid_cands else max(cand_bool, key=lambda m: m.sum())
            cand_full = (
                cv2.resize(post_small.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST) > 0
                if scale_sam != 1.0 else post_small.copy()
            )
            cand_raw_masks.append(cand_full)

        if hasattr(predictor, "reset_predictor"):
            try:
                predictor.reset_predictor()
            except Exception:
                pass
        if device == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_post = (time.perf_counter() - t0) * 1000.0

        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        return {
            "raw_masks": np.stack(raw_masks, axis=0),
            "cand_raw_masks": np.stack(cand_raw_masks, axis=0),
            "timing_ms": {
                "preprocess": round(t_pre, 2),
                "encode": round(t_enc, 2),
                "decode": round(t_dec, 2),
                "postprocess": round(t_post, 2),
                "total": round(t_pre + t_enc + t_dec + t_post, 2),
            },
            "peak_vram_mib": peak_vram,
            "cpu_ram_mib": get_cpu_ram_mib(),
            "oom": False,
        }

    # Warm-up 2 images
    for w_fn in pending[:min(2, len(pending))]:
        w_insts = inst_by_file[w_fn]
        w_img = cv2.cvtColor(cv2.imread(w_insts[0]["image_path"]), cv2.COLOR_BGR2RGB)
        run_boxes(w_img, [x["bbox_xyxy"] for x in w_insts])

    t_start = time.perf_counter()
    for idx, fn in enumerate(pending):
        stem = Path(fn).stem
        npz_file = CACHE_DIR / f"sam2_{stem}.npz"
        gt_insts = inst_by_file[fn]
        img_rgb = cv2.cvtColor(cv2.imread(gt_insts[0]["image_path"]), cv2.COLOR_BGR2RGB)

        out_oracle = run_boxes(img_rgb, [x["bbox_xyxy"] for x in gt_insts])
        out_yolo = run_boxes(img_rgb, [p["bbox_xyxy"] for p in yolo_data[fn]["preds"]])

        np.savez_compressed(
            npz_file,
            oracle_raw=out_oracle["raw_masks"],
            oracle_cand_raw=out_oracle["cand_raw_masks"],
            yolo_raw=out_yolo["raw_masks"],
            yolo_cand_raw=out_yolo["cand_raw_masks"],
        )
        meta[fn] = {
            "oracle_timing_ms": out_oracle["timing_ms"],
            "oracle_hardware": {
                "peak_vram_mib": out_oracle["peak_vram_mib"],
                "cpu_ram_mib": out_oracle["cpu_ram_mib"],
                "oom": out_oracle["oom"],
            },
        }
        if (idx + 1) % 25 == 0 or (idx + 1) == len(pending):
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            elapsed = time.perf_counter() - t_start
            print(
                f"[stage:sam2] [{idx+1}/{len(pending)}] {fn}: total={out_oracle['timing_ms']['total']:.1f}ms, "
                f"VRAM={out_oracle['peak_vram_mib']:.1f}MiB | elapsed={elapsed:.1f}s",
                flush=True,
            )

    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[stage:sam2] DONE all {len(target_files)} images in {time.perf_counter() - t_start:.1f}s!", flush=True)


def stage_foodsam_v2():
    import pipeline_config as cfg
    from eval_segmentation_benchmark import FOODSAM_BATCH_WORKER_CODE

    target_files, inst_by_file = load_v2_targets()
    yolo_data = json.loads((CACHE_DIR / "yolo_detections.json").read_text(encoding="utf-8"))

    env_python = Path(cfg.FOODSAM_REPO) / "env" / "Scripts" / "python.exe"
    meta_path = CACHE_DIR / "foodsam_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    pending_tasks = []
    for fn in target_files:
        stem = Path(fn).stem
        npz_file = CACHE_DIR / f"foodsam_{stem}.npz"
        if fn in meta and npz_file.exists():
            continue
        gt_insts = inst_by_file[fn]
        pending_tasks.append({
            "fn": fn,
            "stem": stem,
            "image_path": gt_insts[0]["image_path"],
            "h_orig": gt_insts[0]["height"],
            "w_orig": gt_insts[0]["width"],
            "gt_dets": [
                {
                    "bbox": [int(round(v)) for v in x["bbox_xyxy"]],
                    "class_name": x["vietfood67_class_name"],
                    "confidence": 1.0,
                }
                for x in gt_insts
            ],
            "yolo_dets": [
                {
                    "bbox": [int(round(v)) for v in p["bbox_xyxy"]],
                    "class_name": p["class_name"],
                    "confidence": float(p.get("confidence", 1.0)),
                }
                for p in yolo_data[fn]["preds"]
            ],
        })

    if not pending_tasks:
        print(f"[stage:foodsam] All {len(target_files)} images already cached.")
        return

    ingredient_args = {
        "overlap_breakdown": cfg.FOODSAM_INGREDIENT_OVERLAP_BREAKDOWN,
        "min_area_ratio": cfg.FOODSAM_INGREDIENT_MIN_AREA_RATIO,
        "large_area_flag": cfg.FOODSAM_INGREDIENT_LARGE_AREA_FLAG,
        "max_area_ratio": cfg.FOODSAM_INGREDIENT_MAX_AREA_RATIO,
        "min_purity": cfg.FOODSAM_INGREDIENT_MIN_PURITY,
        "owner_tie_margin": cfg.FOODSAM_INGREDIENT_OWNER_TIE_MARGIN,
        "promote_min_ratio": cfg.FOODSAM_INGREDIENT_PROMOTE_MIN_RATIO,
        "mixed_min_nonstaple": cfg.FOODSAM_MIXED_PLATE_MIN_NONSTAPLE,
        "mixed_group_min_ratio": cfg.FOODSAM_MIXED_PLATE_GROUP_MIN_RATIO,
        "mixed_min_bbox_ratio": cfg.FOODSAM_MIXED_PLATE_MIN_BBOX_RATIO,
    }

    tasks_file = CACHE_DIR / "_foodsam_tasks_v2.json"
    worker_script = CACHE_DIR / "_foodsam_batch_worker_v2.py"
    tasks_file.write_text(
        json.dumps(
            {
                "pps": cfg.FOODSAM_POINTS_PER_SIDE,
                "ingredient_mode": cfg.FOODSAM_INGREDIENT_MODE,
                "ingredient_map": cfg.FOODSAM_INGREDIENT_MAP,
                "suspect_classes": list(cfg.FOODSAM_MIXED_PLATE_SUSPECT_CLASSES),
                "ingredient_args": ingredient_args,
                "erode_kernel": cfg.FOODSAM_ERODE_KERNEL_SIZE,
                "tasks": pending_tasks,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    worker_script.write_text(FOODSAM_BATCH_WORKER_CODE, encoding="utf-8")

    for subpass in ["amg", "setr"]:
        print(f"[stage:foodsam] Running FoodSAM isolated subpass: {subpass} ({len(pending_tasks)} images)...", flush=True)
        cmd = [str(env_python), str(worker_script), subpass, str(tasks_file), str(CACHE_DIR)]
        res = subprocess.run(cmd, cwd=str(ROOT))
        if res.returncode != 0:
            raise RuntimeError(f"FoodSAM subpass '{subpass}' failed with exit code {res.returncode}")


def morphology_group(dish_type: str) -> str:
    if dish_type in ("soup_bowl", "large_bowl", "rice_bowl"):
        return "soup_bowl"
    if dish_type == "flat_plate":
        return "dry_plate"
    return "discrete_item"


def stage_report_v2():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from eval_segmentation_benchmark import coco_poly_to_mask, compute_mask_metrics, match_boxes_one_to_one
    from food_segmentation import erode_boundary
    from volume_nutrition import VolumeNutritionEstimator

    target_files, inst_by_file = load_v2_targets()
    coco = json.loads(COCO_PATH.read_text(encoding="utf-8"))
    ann_by_id = {a["id"]: a for a in coco["annotations"]}
    yolo_data = json.loads((CACHE_DIR / "yolo_detections.json").read_text(encoding="utf-8"))
    z_marker_map = json.loads(Z_MARKER_PATH.read_text(encoding="utf-8"))

    metas = {
        "mobilesam": json.loads((CACHE_DIR / "mobilesam_meta.json").read_text(encoding="utf-8")),
        "sam2": json.loads((CACHE_DIR / "sam2_meta.json").read_text(encoding="utf-8")),
        "foodsam": json.loads((CACHE_DIR / "foodsam_meta.json").read_text(encoding="utf-8")),
    }

    vol_est = VolumeNutritionEstimator()

    # Metric accumulators: model_mode -> list of per-instance metric dicts
    oracle_metrics = defaultdict(list)  # keys: mobilesam_raw, mobilesam_erode, mobilesam_cand_raw, sam2_raw, sam2_erode, sam2_cand_raw, foodsam_raw, foodsam_erode
    e2e_th1 = defaultdict(list)         # keys: mobilesam, sam2, foodsam
    e2e_th2 = defaultdict(list)
    e2e_success_cnt = defaultdict(int)
    total_gt_insts = 0

    # Downstream mass accumulators (N=500 groups, N=415 full meals)
    mass_grp = defaultdict(lambda: ([], []))  # key -> (preds, gts)
    mass_meal = defaultdict(lambda: ([], []))

    for idx, fn in enumerate(target_files):
        stem = Path(fn).stem
        insts = inst_by_file[fn]
        h_orig, w_orig = insts[0]["height"], insts[0]["width"]
        gt_masks = [coco_poly_to_mask(ann_by_id[x["annotation_id"]]["segmentation"], h_orig, w_orig) for x in insts]
        total_gt_insts += len(insts)

        ms_npz = np.load(CACHE_DIR / f"mobilesam_{stem}.npz")
        s2_npz = np.load(CACHE_DIR / f"sam2_{stem}.npz")
        fs_npz = np.load(CACHE_DIR / f"foodsam_{stem}.npz")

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

        # 1. Oracle mask metrics
        model_oracle_masks = {
            "mobilesam_raw": ms_npz["oracle_raw"].astype(bool),
            "mobilesam_cand_raw": ms_npz["oracle_cand_raw"].astype(bool),
            "sam2_raw": s2_npz["oracle_raw"].astype(bool),
            "sam2_cand_raw": s2_npz["oracle_cand_raw"].astype(bool),
            "foodsam_raw": fs_npz["oracle_raw"].astype(bool),
            "foodsam_erode": fs_npz["oracle_post"].astype(bool),
        }

        for gi, inst in enumerate(insts):
            gtm = gt_masks[gi]
            bbox = inst["bbox_xyxy"]
            morph = morphology_group(inst["dish_type"])
            cls_s = inst["short_class"]

            for mk, arr in model_oracle_masks.items():
                pm = arr[gi]
                if pm.shape[:2] != (h_orig, w_orig):
                    pm = cv2.resize(pm.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST).astype(bool)
                m_dict = compute_mask_metrics(pm, gtm, bbox)
                m_dict["morph"] = morph
                m_dict["cls"] = cls_s
                oracle_metrics[mk].append(m_dict)

            # Also compute erode 3x3 on raw for MobileSAM & SAM 2.1
            for base_k in ("mobilesam", "sam2"):
                pm_r = model_oracle_masks[f"{base_k}_raw"][gi]
                if pm_r.shape[:2] != (h_orig, w_orig):
                    pm_r = cv2.resize(pm_r.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST).astype(bool)
                er = erode_boundary(pm_r, 3)
                pm_e = er if er.any() else pm_r
                m_dict = compute_mask_metrics(pm_e, gtm, bbox)
                m_dict["morph"] = morph
                m_dict["cls"] = cls_s
                oracle_metrics[f"{base_k}_erode"].append(m_dict)

        # 2. YOLO Box Prompt E2E mask metrics (normalized class match)
        y_preds = yolo_data[fn]["preds"]
        y_norm = [{**p, "short_class": norm_cls(p["short_class"])} for p in y_preds]
        g_norm = [{**g, "short_class": norm_cls(g["short_class"])} for g in insts]
        awr_m, rem_p1, rem_g1 = match_boxes_one_to_one(y_norm, g_norm, iou_thr=0.5, require_same_class=True)
        sub_agn, _, _ = match_boxes_one_to_one(
            [y_norm[i] for i in rem_p1], [g_norm[j] for j in rem_g1], iou_thr=0.5, require_same_class=False
        )

        yolo_masks_map = {
            "mobilesam": ms_npz["yolo_cand_raw"].astype(bool),
            "sam2": s2_npz["yolo_cand_raw"].astype(bool),
            "foodsam": fs_npz["yolo_raw"].astype(bool),
        }
        for mname, ym_arr in yolo_masks_map.items():
            for pi, gi, _ in awr_m:
                pm = ym_arr[pi]
                if pm.shape[:2] != (h_orig, w_orig):
                    pm = cv2.resize(pm.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST).astype(bool)
                iou_v = compute_mask_metrics(pm, gt_masks[gi], y_preds[pi]["bbox_xyxy"])["iou"]
                e2e_th1[mname].append(iou_v)
                if iou_v >= 0.5:
                    e2e_success_cnt[mname] += 1
            for spi, sgi, _ in sub_agn:
                pi, gi = rem_p1[spi], rem_g1[sgi]
                pm = ym_arr[pi]
                if pm.shape[:2] != (h_orig, w_orig):
                    pm = cv2.resize(pm.astype(np.uint8), (w_orig, h_orig), interpolation=cv2.INTER_NEAREST).astype(bool)
                iou_v = compute_mask_metrics(pm, gt_masks[gi], y_preds[pi]["bbox_xyxy"])["iou"]
                e2e_th2[mname].append(iou_v)

        # 3. Downstream Mass Estimation (Oracle GT Mask vs MobileSAM C vs SAM 2.1 C vs FoodSAM Raw)
        vol_inputs = {
            "gt_mask": gt_masks,
            "mobilesam_c": [model_oracle_masks["mobilesam_cand_raw"][i] for i in range(len(insts))],
            "sam2_c": [model_oracle_masks["sam2_cand_raw"][i] for i in range(len(insts))],
            "foodsam_raw": [model_oracle_masks["foodsam_raw"][i] for i in range(len(insts))],
        }
        est_mass_by_src = {}
        for vsrc, mlist in vol_inputs.items():
            ests_m = []
            for gi, inst in enumerate(insts):
                m = mlist[gi]
                mv = cv2.resize(m.astype(np.uint8), (w_vol, h_vol), interpolation=cv2.INTER_NEAREST).astype(bool) if m.shape[:2] != (h_vol, w_vol) else m
                bx1, by1, bx2, by2 = inst["bbox_xyxy"]
                b_vol = (int(round(bx1 * sx)), int(round(by1 * sy)), int(round(bx2 * sx)), int(round(by2 * sy)))
                e = vol_est.estimate(
                    depth_map_mm=depth_mm, food_mask=mv, class_name=inst["vietfood67_class_name"],
                    mm_per_pixel=mm_px, scale_source=scale_src, bbox=b_vol,
                    K=K, depth_anchored=d_anc, z_marker_mm=zm, scene_classes=scene_cls,
                )
                ests_m.append(e.mass_g)
            est_mass_by_src[vsrc] = ests_m

        grouped = defaultdict(list)
        meal_gt = 0.0
        meal_pr = {k: 0.0 for k in vol_inputs}
        complete, has_m_only = True, False
        for gi, inst in enumerate(insts):
            stt = inst["mapping_status"]
            if stt == "exact_1to1" and inst["gt_weight_g"] is not None:
                gt_w = float(inst["gt_weight_g"])
                meal_gt += gt_w
                for vsrc in vol_inputs:
                    mass_grp[vsrc][0].append(est_mass_by_src[vsrc][gi])
                    mass_grp[vsrc][1].append(gt_w)
                    meal_pr[vsrc] += est_mass_by_src[vsrc][gi]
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
            meal_gt += gt_w
            for vsrc in vol_inputs:
                pm_sum = sum(est_mass_by_src[vsrc][i] for i in gis)
                mass_grp[vsrc][0].append(pm_sum)
                mass_grp[vsrc][1].append(gt_w)
                meal_pr[vsrc] += pm_sum
        if complete and not has_m_only and meal_gt > 0:
            for vsrc in vol_inputs:
                mass_meal[vsrc][0].append(meal_pr[vsrc])
                mass_meal[vsrc][1].append(meal_gt)

        ms_npz.close()
        s2_npz.close()
        fs_npz.close()
        del depth_mm, gt_masks
        if (idx + 1) % 100 == 0:
            gc.collect()
            print(f"[stage:report] Processed {idx+1}/{len(target_files)} images...", flush=True)

    def agg_seg(records):
        ious = [r["iou"] for r in records]
        dices = [r["dice"] for r in records]
        bious = [r["biou"] for r in records]
        by_c = defaultdict(list)
        for r in records:
            by_c[r["cls"]].append(r["iou"])
        return {
            "n": len(records),
            "micro_miou": float(np.mean(ious)),
            "macro_miou": float(np.mean([np.mean(v) for v in by_c.values()])),
            "micro_dice": float(np.mean(dices)),
            "boundary_iou": float(np.mean(bious)),
            "success_50_pct": float(np.mean([x >= 0.5 for x in ious]) * 100.0),
            "underseg_pct": float(np.mean([r["under_2_3"] for r in records]) * 100.0),
            "overseg_pct": float(np.mean([r["over_95"] for r in records]) * 100.0),
            "outside_box_pct": float(np.mean([r["spill_outside_bbox"] for r in records]) * 100.0),
        }

    def agg_mass(preds, gts):
        p = np.array(preds, dtype=float)
        g = np.array(gts, dtype=float)
        return {
            "n": int(len(p)),
            "mae": float(np.mean(np.abs(p - g))),
            "rmse": float(np.sqrt(np.mean((p - g) ** 2))),
            "mape": float(np.mean(np.abs(p - g) / g * 100.0)),
            "r": float(np.corrcoef(p, g)[0, 1]),
        }

    def agg_hw(meta_dict):
        pre, enc, dec, post, tot, vram, ram = [], [], [], [], [], [], []
        ooms = 0
        for v in meta_dict.values():
            t = v.get("oracle_timing_ms") or v.get("oracle_timing")
            pre.append(t["preprocess"])
            enc.append(t["encode"])
            dec.append(t["decode"])
            post.append(t["postprocess"])
            tot.append(t["total"])
            if "oracle_hardware" in v:
                vram.append(v["oracle_hardware"]["peak_vram_mib"])
                ram.append(v["oracle_hardware"]["cpu_ram_mib"])
                if v["oracle_hardware"].get("oom"):
                    ooms += 1
            else:
                vram.append(v["oracle_peak_vram_mib"])
                ram.append(v["oracle_cpu_ram_mib"])
        return {
            "n_images": len(tot),
            "preprocess_ms": float(np.mean(pre)),
            "encode_ms": float(np.mean(enc)),
            "decode_ms": float(np.mean(dec)),
            "postprocess_ms": float(np.mean(post)),
            "total_mean_ms": float(np.mean(tot)),
            "total_std_ms": float(np.std(tot)),
            "total_p50_ms": float(np.percentile(tot, 50)),
            "total_p95_ms": float(np.percentile(tot, 95)),
            "peak_vram_mib": float(np.max(vram)),
            "mean_cpu_ram_mib": float(np.mean(ram)),
            "oom_count": int(ooms),
        }

    oracle_summary = {k: agg_seg(v) for k, v in oracle_metrics.items()}
    morph_summary = {}
    for m_key in ("mobilesam_cand_raw", "sam2_cand_raw", "foodsam_raw", "mobilesam_raw", "sam2_raw"):
        morph_summary[m_key] = {}
        for mg in ("soup_bowl", "dry_plate", "discrete_item"):
            sub = [r for r in oracle_metrics[m_key] if r["morph"] == mg]
            morph_summary[m_key][mg] = {
                "n": len(sub),
                "miou": float(np.mean([r["iou"] for r in sub])),
                "biou": float(np.mean([r["biou"] for r in sub])),
            }

    e2e_summary = {}
    for mname in ("mobilesam", "sam2", "foodsam"):
        e2e_summary[mname] = {
            "th1_n": len(e2e_th1[mname]),
            "th1_miou": float(np.mean(e2e_th1[mname])),
            "th2_n": len(e2e_th2[mname]),
            "th2_miou": float(np.mean(e2e_th2[mname])),
            "full_chain_success_n": int(e2e_success_cnt[mname]),
            "full_chain_success_pct": float(e2e_success_cnt[mname] / total_gt_insts * 100.0),
        }

    out = {
        "n_images": len(target_files),
        "n_instances": total_gt_insts,
        "oracle_segmentation": oracle_summary,
        "morphology_breakdown": morph_summary,
        "e2e_yolo_prompt": e2e_summary,
        "hardware_latency": {k: agg_hw(v) for k, v in metas.items()},
        "downstream_mass_groups_500": {k: agg_mass(*v) for k, v in mass_grp.items()},
        "downstream_mass_meals_415": {k: agg_mass(*v) for k, v in mass_meal.items()},
    }
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print clean summary
    print("\n=== ORACLE BOX SEGMENTATION (418 IMAGES / 552 INSTANCES) ===")
    for k in ("mobilesam_raw", "mobilesam_erode", "mobilesam_cand_raw", "sam2_raw", "sam2_erode", "sam2_cand_raw", "foodsam_raw", "foodsam_erode"):
        s = oracle_summary[k]
        print(f"  {k:20s} | mIoU={s['micro_miou']:.4f} | Macro={s['macro_miou']:.4f} | Dice={s['micro_dice']:.4f} | BIoU={s['boundary_iou']:.4f} | S@0.5={s['success_50_pct']:5.1f}% | Under={s['underseg_pct']:4.1f}%")

    print("\n=== HARDWARE & LATENCY (418 IMAGES, ISOLATED PROCESSES) ===")
    for k in ("mobilesam", "sam2", "foodsam"):
        h = out["hardware_latency"][k]
        print(f"  {k:12s} | Mean={h['total_mean_ms']:7.1f}±{h['total_std_ms']:6.1f}ms | P50={h['total_p50_ms']:6.1f}ms | P95={h['total_p95_ms']:7.1f}ms | PeakVRAM={h['peak_vram_mib']:6.1f}MiB")

    print("\n=== DOWNSTREAM MASS ACCURACY (500 GROUPS / 415 FULL-MEAL) ===")
    for k in ("gt_mask", "mobilesam_c", "sam2_c", "foodsam_raw"):
        g = out["downstream_mass_groups_500"][k]
        m = out["downstream_mass_meals_415"][k]
        print(f"  {k:14s} | Groups: MAE={g['mae']:5.2f}g MAPE={g['mape']:5.2f}% r={g['r']:.3f} | Full-Meal: MAE={m['mae']:5.2f}g MAPE={m['mape']:5.2f}%")

    # Figure 10: 3-Model Comparison on 418 Images (2-panel 300-DPI)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Segoe UI"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.0), dpi=300)

    # Panel A: Segmentation Quality (Micro mIoU, Boundary IoU, E2E Success)
    models = ["MobileSAM\n(Config C)", "SAM 2.1\n(Config C)", "FoodSAM\n(AMG+SETR)"]
    x = np.arange(len(models))
    w = 0.25
    miou_vals = [oracle_summary["mobilesam_cand_raw"]["micro_miou"] * 100,
                 oracle_summary["sam2_cand_raw"]["micro_miou"] * 100,
                 oracle_summary["foodsam_raw"]["micro_miou"] * 100]
    biou_vals = [oracle_summary["mobilesam_cand_raw"]["boundary_iou"] * 100,
                 oracle_summary["sam2_cand_raw"]["boundary_iou"] * 100,
                 oracle_summary["foodsam_raw"]["boundary_iou"] * 100]
    succ_vals = [e2e_summary["mobilesam"]["full_chain_success_pct"],
                 e2e_summary["sam2"]["full_chain_success_pct"],
                 e2e_summary["foodsam"]["full_chain_success_pct"]]

    b1 = ax1.bar(x - w, miou_vals, w, label="Oracle Micro mIoU (%)", color="#2ecc71", edgecolor="#2c3e50")
    b2 = ax1.bar(x, biou_vals, w, label="Oracle Boundary IoU (%)", color="#3498db", edgecolor="#2c3e50")
    b3 = ax1.bar(x + w, succ_vals, w, label="E2E Toàn chuỗi IoU≥0.5 (%)", color="#f39c12", edgecolor="#2c3e50")
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Phần trăm (%) ↑", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 112)
    ax1.set_title("A. So sánh chất lượng phân đoạn (418 ảnh / 552 thực thể)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", linestyle=":", alpha=0.55)
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: Downstream Mass MAPE vs Latency & VRAM Bubble/Bar
    m_keys_b = ["gt_mask", "mobilesam_c", "sam2_c", "foodsam_raw"]
    m_labels_b = ["GT Polygon\n(Oracle)", "MobileSAM\nConfig C", "SAM 2.1\nConfig C", "FoodSAM\n(AMG+SETR)"]
    m_colors_b = ["#27ae60", "#2ecc71", "#3498db", "#e74c3c"]
    grp_mapes = [out["downstream_mass_groups_500"][k]["mape"] for k in m_keys_b]
    meal_mapes = [out["downstream_mass_meals_415"][k]["mape"] for k in m_keys_b]
    xb = np.arange(len(m_keys_b))
    wb = 0.34
    bb1 = ax2.bar(xb - wb / 2, grp_mapes, wb, label="Nhóm món (500 nhóm)", color=m_colors_b, edgecolor="#2c3e50")
    bb2 = ax2.bar(xb + wb / 2, meal_mapes, wb, label="Trọn bữa (415 Full-Meal)", color=m_colors_b, alpha=0.55, hatch="//", edgecolor="#2c3e50")
    for bars in (bb1, bb2):
        for bar in bars:
            v = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(m_labels_b, fontsize=9.2, fontweight="bold")
    ax2.set_ylabel("MAPE khối lượng hạ nguồn (%) ↓", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(grp_mapes + meal_mapes) * 1.25)
    ax2.set_title("B. Tác động đến sai số khối lượng hạ nguồn (A1–C6 + ArUco)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", linestyle=":", alpha=0.55)
    ax2.legend(loc="upper left", fontsize=8.8)

    plt.tight_layout()
    fig_path = FIG_DIR / "fig10_3sam_comparison_418_v2.png"
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    shutil.copy2(fig_path, ARTIFACT_DIR / fig_path.name)
    print(f"\nSaved {fig_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["sam2", "foodsam", "report"])
    args = parser.parse_args()
    if args.stage == "sam2":
        stage_sam2_v2()
    elif args.stage == "foodsam":
        stage_foodsam_v2()
    elif args.stage == "report":
        stage_report_v2()
