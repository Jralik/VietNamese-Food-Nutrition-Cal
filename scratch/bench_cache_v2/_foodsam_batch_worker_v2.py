
import gc
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import ctypes
from ctypes import wintypes
import cv2
import numpy as np
import torch

FOODSAM_ROOT = Path(r"D:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodSAM")
sys.path.insert(0, str(FOODSAM_ROOT))
sys.path.insert(0, str(FOODSAM_ROOT / "FoodSAM"))

from foodsam_infer import (
    CATEGORY_TXT,
    build_dish_masks,
    extract_ingredients,
    label_masks,
    load_category_names,
)

def erode_mask(mask_bool: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    if kernel_size <= 0:
        return mask_bool
    k = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.erode(mask_bool.astype(np.uint8), k, iterations=1) > 0

class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]

def get_ram_mib() -> float:
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        fn = ctypes.windll.kernel32.K32GetProcessMemoryInfo
        fn.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
        fn.restype = wintypes.BOOL
        get_proc = ctypes.windll.kernel32.GetCurrentProcess
        get_proc.restype = wintypes.HANDLE
        if fn(get_proc(), ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024 ** 2), 1)
    except Exception:
        pass
    return 0.0

def run_amg_pass(tasks_file: Path, cache_dir: Path):
    tasks_cfg = json.load(open(tasks_file, encoding="utf-8"))
    tasks = tasks_cfg["tasks"]
    pps = int(tasks_cfg.get("pps", 16))
    if not tasks:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        _w = torch.zeros((2, 2), device="cuda") @ torch.zeros((2, 2), device="cuda")
        del _w
        torch.cuda.synchronize()

    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    from sam2.build_sam import build_sam2

    local_ckpt = r"C:\Users\huynh\.cache\huggingface\hub\models--facebook--sam2.1-hiera-small\snapshots\ee5bba1d82bb8749febdf90f45e84b687142ba03\sam2.1_hiera_small.pt"
    sam2_model = build_sam2("configs/sam2.1/sam2.1_hiera_s.yaml", local_ckpt, device=device)
    amg_gen = SAM2AutomaticMaskGenerator(
        sam2_model,
        output_mode="binary_mask",
        points_per_side=pps,
        points_per_batch=16,
    )
    max_side = 1024

    def generate_amg(image_rgb: np.ndarray):
        h0, w0 = image_rgb.shape[:2]
        scale = min(1.0, max_side / max(h0, w0))
        if scale < 1.0:
            amg_input = cv2.resize(
                image_rgb,
                (int(round(w0 * scale)), int(round(h0 * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            amg_input = image_rgb
        with torch.no_grad():
            masks = amg_gen.generate(amg_input)
        out = []
        for m in masks:
            seg = np.asarray(m["segmentation"], dtype=bool)
            if scale < 1.0:
                seg = cv2.resize(
                    seg.astype(np.uint8), (w0, h0), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            out.append({"segmentation": seg})
        return out

    # Warm-up on first image
    w_img = cv2.cvtColor(cv2.imread(tasks[0]["image_path"]), cv2.COLOR_BGR2RGB)
    _ = generate_amg(w_img)
    del w_img, _
    gc.collect()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    for idx, t in enumerate(tasks):
        stem = t["stem"]
        amg_npz = cache_dir / f"_amg_{stem}.npz"
        if amg_npz.exists():
            print(f"[stage:foodsam:amg] [{idx+1}/{len(tasks)}] {t['fn']}: (amg cached)", flush=True)
            continue
        img_rgb = cv2.cvtColor(cv2.imread(t["image_path"]), cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        sam_masks = generate_amg(img_rgb)
        if device == "cuda":
            torch.cuda.synchronize()
        t_amg_ms = (time.perf_counter() - t0) * 1000.0
        peak_sam = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
        ram_mib = get_ram_mib()

        segs = (
            np.stack([m["segmentation"] for m in sam_masks], axis=0)
            if sam_masks
            else np.zeros((0, h, w), dtype=bool)
        )
        np.savez_compressed(
            amg_npz,
            segs=segs,
            t_amg_ms=np.array(t_amg_ms, dtype=np.float64),
            peak_sam_mib=np.array(peak_sam, dtype=np.float64),
            ram_mib=np.array(ram_mib, dtype=np.float64),
        )
        num_masks = len(sam_masks)
        del sam_masks, segs, img_rgb
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        print(
            f"[stage:foodsam:amg] [{idx+1}/{len(tasks)}] {t['fn']}: "
            f"amg={t_amg_ms:.1f}ms, masks={num_masks}, VRAM={peak_sam:.1f}MiB",
            flush=True,
        )


def run_setr_merge_pass(tasks_file: Path, cache_dir: Path):
    tasks_cfg = json.load(open(tasks_file, encoding="utf-8"))
    tasks = tasks_cfg["tasks"]
    if not tasks:
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        _w = torch.zeros((2, 2), device="cuda") @ torch.zeros((2, 2), device="cuda")
        del _w
        torch.cuda.synchronize()

    category_names = load_category_names(str(CATEGORY_TXT))
    config_default = str(FOODSAM_ROOT / "configs" / "setr_mla_foodseg103_1x.py")
    ckpt_default = str(FOODSAM_ROOT / "ckpts" / "SETR_MLA" / "iter_80000.pth")

    import foodseg_vit_mla  # noqa: F401
    from mmengine.config import Config
    from mmseg.apis import init_model, inference_model

    mm_cfg = Config.fromfile(config_default)
    mm_cfg.test_pipeline = [
        step for step in mm_cfg.test_pipeline if step.get("type") != "Resize"
    ]
    setr_model = init_model(mm_cfg, ckpt_default, device="cuda:0" if device == "cuda" else "cpu")
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    def infer_setr_map(img_path: str) -> np.ndarray:
        img_bgr = cv2.imread(img_path)
        h0, w0 = img_bgr.shape[:2]
        scale = 768.0 / float(min(h0, w0))
        w_in = max(768, min(1280, int(round(w0 * scale))))
        h_in = max(768, min(1280, int(round(h0 * scale))))
        inp_bgr = cv2.resize(img_bgr, (w_in, h_in), interpolation=cv2.INTER_AREA)
        with torch.no_grad():
            res = inference_model(setr_model, inp_bgr)
        smap = res.pred_sem_seg.data.squeeze(0).cpu().numpy().astype(np.int32)
        del res, inp_bgr, img_bgr
        if smap.shape[0] != h0 or smap.shape[1] != w0:
            smap = cv2.resize(smap, (w0, h0), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        return smap

    # Warm-up on first image
    _ = infer_setr_map(tasks[0]["image_path"])
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    ing_args_dict = tasks_cfg.get("ingredient_args", {})
    args_ns = SimpleNamespace(
        pps=int(tasks_cfg.get("pps", 16)),
        ingredient_mode=tasks_cfg.get("ingredient_mode", "breakdown_and_extra"),
        overlap_breakdown=float(ing_args_dict.get("overlap_breakdown", 0.5)),
        min_area_ratio=float(ing_args_dict.get("min_area_ratio", 0.008)),
        large_area_flag=float(ing_args_dict.get("large_area_flag", 0.5)),
        max_area_ratio=float(ing_args_dict.get("max_area_ratio", 0.75)),
        min_purity=float(ing_args_dict.get("min_purity", 0.6)),
        owner_tie_margin=float(ing_args_dict.get("owner_tie_margin", 0.05)),
        promote_min_ratio=float(ing_args_dict.get("promote_min_ratio", 0.001)),
        mixed_min_nonstaple=int(ing_args_dict.get("mixed_min_nonstaple", 3)),
        mixed_group_min_ratio=float(ing_args_dict.get("mixed_group_min_ratio", 0.002)),
        mixed_min_bbox_ratio=float(ing_args_dict.get("mixed_min_bbox_ratio", 0.10)),
    )
    ingredient_map = tasks_cfg.get("ingredient_map", {})
    suspect_classes = set(tasks_cfg.get("suspect_classes", []))
    erode_k = int(tasks_cfg.get("erode_kernel", 3))

    meta_path = cache_dir / "foodsam_meta.json"
    meta = json.load(open(meta_path, encoding="utf-8")) if meta_path.exists() else {}

    def merge_for_detections(sam_masks, mask_labels, seg_map, dets_input, h, w):
        image_area = float(h * w)
        t_d0 = time.perf_counter()
        sam_by_det = {}
        for di, det in enumerate(dets_input):
            bx1, by1, bx2, by2 = [float(v) for v in det["bbox"]]
            candidates = []
            for mi, m in enumerate(sam_masks):
                seg = m["segmentation"]
                area = float(seg.sum())
                if area == 0 or area > 0.95 * image_area:
                    continue
                label_id, _, _ = mask_labels[mi]
                if label_id == 0:
                    continue
                ys, xs = np.nonzero(seg)
                cx_m, cy_m = float(xs.mean()), float(ys.mean())
                if not (bx1 <= cx_m <= bx2 and by1 <= cy_m <= by2):
                    continue
                candidates.append((area, mi))
            candidates.sort(key=lambda item: -item[0])
            sam_by_det[di] = [mi for _, mi in candidates]

        dish_masks = build_dish_masks(sam_masks, seg_map, dets_input, sam_by_det, h, w)
        t_dish_ms = (time.perf_counter() - t_d0) * 1000.0
        matched_dets = [di for di, (_, _, cov) in enumerate(dish_masks) if cov > 0.02]

        t_e0 = time.perf_counter()
        extras, extras_masks, breakdowns, candidate_count, suppressed = extract_ingredients(
            seg_map, dets_input, matched_dets, args_ns, ingredient_map,
            suspect_classes, category_names, h, w
        )
        t_ext_ms = (time.perf_counter() - t_e0) * 1000.0
        if args_ns.ingredient_mode == "breakdown_only":
            extras, extras_masks = [], []

        t_p0 = time.perf_counter()
        raw_list, post_list = [], []
        for di in range(len(dets_input)):
            rm = dish_masks[di][0]
            raw_list.append(rm)
            if rm.any():
                er = erode_mask(rm, erode_k)
                pm = er if er.any() else rm.copy()
            else:
                pm = rm.copy()
            post_list.append(pm)
        t_post_ms = (time.perf_counter() - t_p0) * 1000.0

        raw_arr = np.stack(raw_list, axis=0) if raw_list else np.zeros((0, h, w), dtype=bool)
        post_arr = np.stack(post_list, axis=0) if post_list else np.zeros((0, h, w), dtype=bool)

        extras_raw_arr = np.stack(extras_masks, axis=0) if extras_masks else np.zeros((0, h, w), dtype=bool)
        extras_post_list = []
        for em in extras_masks:
            er = erode_mask(em, erode_k)
            extras_post_list.append(er if er.any() else em.copy())
        extras_post_arr = np.stack(extras_post_list, axis=0) if extras_post_list else np.zeros((0, h, w), dtype=bool)

        return {
            "raw_masks": raw_arr,
            "post_masks": post_arr,
            "extras_raw": extras_raw_arr,
            "extras_post": extras_post_arr,
            "extras_meta": extras,
            "t_dish_ms": t_dish_ms,
            "t_ext_ms": t_ext_ms,
            "t_post_ms": t_post_ms,
        }

    for idx, t in enumerate(tasks):
        fn = t["fn"]
        stem = t["stem"]
        npz_file = cache_dir / f"foodsam_{stem}.npz"
        if fn in meta and npz_file.exists():
            print(f"[stage:foodsam:setr] [{idx+1}/{len(tasks)}] {fn}: (setr cached)", flush=True)
            continue
        amg_npz = cache_dir / f"_amg_{stem}.npz"
        amg_data = np.load(amg_npz)
        segs = amg_data["segs"].astype(bool)
        t_amg_ms = float(amg_data["t_amg_ms"])
        peak_sam = float(amg_data["peak_sam_mib"])
        amg_ram = float(amg_data["ram_mib"])
        amg_data.close()

        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        seg_map = infer_setr_map(t["image_path"])
        if device == "cuda":
            torch.cuda.synchronize()
        t_setr_ms = (time.perf_counter() - t0) * 1000.0
        peak_setr = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if device == "cuda" else 0.0
        setr_ram = get_ram_mib()

        h, w = int(t["h_orig"]), int(t["w_orig"])
        sam_masks = [{"segmentation": segs[i]} for i in range(segs.shape[0])]
        mask_labels = label_masks([segs[i] for i in range(segs.shape[0])], seg_map, category_names)

        out_oracle = merge_for_detections(sam_masks, mask_labels, seg_map, t["gt_dets"], h, w)
        out_yolo = merge_for_detections(sam_masks, mask_labels, seg_map, t["yolo_dets"], h, w)

        np.savez_compressed(
            npz_file,
            oracle_raw=out_oracle["raw_masks"],
            oracle_post=out_oracle["post_masks"],
            yolo_raw=out_yolo["raw_masks"],
            yolo_post=out_yolo["post_masks"],
            yolo_extras_raw=out_yolo["extras_raw"],
            yolo_extras_post=out_yolo["extras_post"],
        )

        t_dish_ms = out_oracle["t_dish_ms"]
        t_ext_ms = out_oracle["t_ext_ms"]
        t_post_ms = out_oracle["t_post_ms"]
        total_ms = t_amg_ms + t_setr_ms + t_dish_ms + t_ext_ms + t_post_ms
        peak_vram = round(max(peak_sam, peak_setr), 1)
        cpu_ram = round(max(amg_ram, setr_ram), 1)

        meta[fn] = {
            "oracle_timing_ms": {
                "preprocess": 0.0,
                "encode": round(t_amg_ms + t_setr_ms, 2),
                "amg_ms": round(t_amg_ms, 2),
                "setr_ms": round(t_setr_ms, 2),
                "decode": round(t_dish_ms + t_ext_ms, 2),
                "postprocess": round(t_post_ms, 2),
                "total": round(total_ms, 2),
            },
            "oracle_hardware": {
                "peak_vram_mib": peak_vram,
                "peak_vram_detail": {"sam2_amg_mib": round(peak_sam, 1), "setr_mib": round(peak_setr, 1)},
                "cpu_ram_mib": cpu_ram,
                "oom": False,
            },
            "yolo_extras_meta": out_yolo["extras_meta"],
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        try:
            amg_npz.unlink()
        except Exception:
            pass

        del segs, sam_masks, mask_labels, seg_map, out_oracle, out_yolo
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

        print(
            f"[stage:foodsam:setr] [{idx+1}/{len(tasks)}] {fn}: "
            f"total={total_ms:.1f}ms (amg={t_amg_ms:.0f}ms, setr={t_setr_ms:.0f}ms), VRAM={peak_vram:.1f}MiB",
            flush=True,
        )

if __name__ == "__main__":
    mode = sys.argv[1]
    tasks_file = Path(sys.argv[2])
    cache_dir = Path(sys.argv[3])
    if mode == "amg":
        run_amg_pass(tasks_file, cache_dir)
    elif mode == "setr":
        run_setr_merge_pass(tasks_file, cache_dir)
