"""Backend dùng chung cho phiên bản Gradio / Hugging Face Spaces.

Giữ 100% logic của bản Streamlit:
- Hồ sơ thể trạng: BMI, BMR (Mifflin-St Jeor), TDEE, RNI 2016/RDA, biểu đồ Plotly, PDF.
- Quét món ăn: YOLOv10b + tùy chọn Ensemble YOLOv10b & YOLO26m ONNX, khử trùng lặp khác lớp,
  gộp nguyên liệu nằm bên trong món cha, MobileSAM / SAM2 + Depth Anything V2 + ArUco 30 mm,
  chế độ 1 ảnh & Đa góc chụp (Multi-View Median), Traffic-Light, xuất JPG / CSV / JSON.
- Tư vấn AI: chạy Qwen/Qwen3.5-4B trực tiếp trên ZeroGPU (@spaces.GPU) nếu khả dụng,
  tự động fallback sang HF Router (HF_TOKEN), Gemini, OpenRouter, Cerebras, Cloudflare,
  Ollama Local hoặc Rule Engine khi không có GPU/API Key.
"""

import os

try:
    import spaces  # type: ignore  # ZeroGPU requires spaces imported before torch

    _HAS_SPACES = True
except ImportError:
    spaces = None
    _HAS_SPACES = False

import base64
import csv
import datetime
import io
import json
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image, ImageOps
from ultralytics import YOLO
from ultralytics.engine.results import Results

import pipeline_config as pc
import ui_components as ui
from class_names import class_names
from nutrition_rule_engine import (
    _dish_prompt_label,
    build_structured_facts,
    calculate_bmi,
    calculate_bmr_mifflin_st_jeor,
    calculate_daily_energy_target,
    ensure_complete_meal_suggestions,
    format_full_day_menu_md,
    format_remaining_meals_md,
    get_llm_advisory_contract,
    plan_full_day_menu,
    plan_remaining_meals,
    suggest_next_meals,
)
from report_pdf import generate_health_profile_pdf

IS_ZEROGPU = os.environ.get("SPACES_ZERO_GPU", "").strip().lower() in ("1", "true", "yes")
_ENV_QWEN = os.environ.get("ENABLE_QWEN_ZEROGPU", "").strip().lower()
ENABLE_QWEN_ZEROGPU = (
    _ENV_QWEN in ("1", "true", "yes")
    or (IS_ZEROGPU and _ENV_QWEN not in ("0", "false", "no"))
)


def _gpu_decorator(duration: int = 90):
    """Dùng @spaces.GPU khi chạy trên ZeroGPU Space, no-op khi chạy local CPU."""
    if _HAS_SPACES and IS_ZEROGPU:
        return spaces.GPU(duration=duration)
    return lambda fn: fn


# ── Constants & Mappings (khớp 100% với main.py & utils.py) ───────────
ACTIVITY_MAP = {
    "Ít vận động (ngồi văn phòng)": 1.2,
    "Vận động nhẹ (1–3 ngày/tuần)": 1.375,
    "Vận động vừa (3–5 ngày/tuần)": 1.55,
    "Vận động nhiều (6–7 ngày/tuần)": 1.725,
    "Vận động rất nhiều (2 lần/ngày)": 1.9,
}
GOAL_MAP = {"Giảm cân": "lose", "Giữ cân": "maintain", "Tăng cân": "gain"}
GOAL_VI = {"lose": "Giảm cân", "maintain": "Giữ cân", "gain": "Tăng cân"}
SEX_VI = {"male": "Nam", "female": "Nữ"}
ACTIVITY_VI = {
    1.2: "Ít vận động (sedentary)",
    1.375: "Vận động nhẹ (lightly active)",
    1.55: "Vận động vừa (moderately active)",
    1.725: "Vận động nhiều (very active)",
    1.9: "Vận động nặng (extra active)",
}


def compute_rda(profile: Dict[str, Any], tdee: float) -> Dict[str, float]:
    """RDA mục tiêu hằng ngày từ TDEE và mục tiêu sức khỏe (khớp main.py)."""
    goal = profile.get("goal", "maintain")
    if goal == "lose":
        calories_target = tdee - 500
    elif goal == "gain":
        calories_target = tdee + 500
    else:
        calories_target = tdee
    return {
        "Calories": max(1200.0, float(calories_target)),
        "Protein": float(profile.get("weight", 65.0)) * 1.6,
        "Fat": (float(calories_target) * 0.25) / 9.0,
        "Saturates": (float(calories_target) * 0.08) / 9.0,
        "Sugar": 50.0,
        "Salt": 6.0,
    }

_NUTRIENT_ORDER = ["Calories", "Protein", "Carbs", "Fat", "Saturates", "Sugar", "Salt"]

COLOR_HIGH = "#FF4A3F"
COLOR_MEDIUM = "#FECB02"
COLOR_LOW = "#85BB2F"
_NUTRI_THRESHOLDS = {
    "per_100g": {
        "Calories": (100, 200),
        "Fat": (3, 17.5),
        "Saturates": (1.5, 5),
        "Sugar": (5, 22.5),
        "Salt": (0.3, 1.5),
    },
    "portion": {
        "Calories": (150, 300),
        "Fat": (5, 21),
        "Saturates": (2, 6),
        "Sugar": (6, 27),
        "Salt": (0.4, 1.8),
    },
}

_SOUP_TOPPING_INGREDIENTS = {
    "Heo quay (Roast pork)", "Thit bo (Beef)", "Thit heo (Pork)",
    "Thit ga (Chicken)", "Thit nuong (Grilled meat)", "Cha (Vietnamese pork roll)",
    "Tom (Shrimp)", "Muc (Squid)", "Ca (Fish)", "Cua (Crab)",
    "Dau hu (Tofu)", "Trung (Egg)", "Long heo (Pork offal)",
    "Bun (Rice vermicelli)", "Rau (Vegetables)", "Ca chua (Tomato)", "Nam (Mushroom)",
}

COMPOSITE_DISH_INGREDIENTS = {
    "Bun mam (Fermented fish noodle soup)": _SOUP_TOPPING_INGREDIENTS,
    "Pho (Vietnamese noodle soup)": _SOUP_TOPPING_INGREDIENTS,
    "Bun bo Hue (Hue beef noodle soup)": _SOUP_TOPPING_INGREDIENTS,
    "Bun rieu (Crab noodle soup)": _SOUP_TOPPING_INGREDIENTS,
    "Hu tieu (Clear rice noodle soup)": _SOUP_TOPPING_INGREDIENTS,
    "Mi Quang (Quang-style noodles)": _SOUP_TOPPING_INGREDIENTS,
    "Banh canh (Vietnamese thick noodle soup)": _SOUP_TOPPING_INGREDIENTS,
    "Bun cha ca (Fish cake noodle soup)": _SOUP_TOPPING_INGREDIENTS,
    "Cao lau (Cao lau noodles)": _SOUP_TOPPING_INGREDIENTS,
    "Chao long (Pork organ congee)": _SOUP_TOPPING_INGREDIENTS,
    "Mi (Egg noodles)": _SOUP_TOPPING_INGREDIENTS,
    "Lau (Hotpot)": _SOUP_TOPPING_INGREDIENTS,
    "Canh (Soup)": _SOUP_TOPPING_INGREDIENTS,
    "Sup cua (Crab soup)": _SOUP_TOPPING_INGREDIENTS,
    "Bun dau (Vermicelli with tofu)": {
        "Bun (Rice vermicelli)", "Dau hu (Tofu)", "Cha (Vietnamese pork roll)",
        "Cha gio (Spring rolls)", "Thit heo (Pork)", "Thit nuong (Grilled meat)",
        "Heo quay (Roast pork)", "Rau (Vegetables)", "Dua leo (Cucumber)", "Chanh (Lime)",
    },
    "Com tam (Broken rice)": {
        "Com (Rice)", "Thit nuong (Grilled meat)", "Thit heo (Pork)", "Thit ga (Chicken)",
        "Heo quay (Roast pork)", "Cha (Vietnamese pork roll)", "Trung (Egg)",
        "Dua leo (Cucumber)", "Ca chua (Tomato)", "Dua chua (Pickled vegetables)", "Rau (Vegetables)",
    },
    "Com chien ga (Fried rice with chicken)": {
        "Com (Rice)", "Thit ga (Chicken)", "Trung (Egg)", "Cha (Vietnamese pork roll)",
        "Dua leo (Cucumber)", "Ca chua (Tomato)", "Dua chua (Pickled vegetables)", "Rau (Vegetables)",
    },
    "Com chien duong chau (Yangzhou fried rice)": {
        "Com (Rice)", "Cha (Vietnamese pork roll)", "Tom (Shrimp)", "Trung (Egg)",
        "Dua leo (Cucumber)", "Ca chua (Tomato)", "Ca rot (Carrot)", "Rau (Vegetables)",
    },
    "Xoi (Sticky rice)": {
        "Thit ga (Chicken)", "Thit heo (Pork)", "Thit nuong (Grilled meat)",
        "Heo quay (Roast pork)", "Cha (Vietnamese pork roll)", "Trung (Egg)",
        "Dua leo (Cucumber)", "Dua chua (Pickled vegetables)",
    },
    "Nui xao bo (Stir-fried macaroni with beef)": {
        "Thit bo (Beef)", "Trung (Egg)", "Ca chua (Tomato)",
        "Dua leo (Cucumber)", "Rau (Vegetables)",
    },
    "Banh cuon (Rolled rice pancake)": {
        "Cha (Vietnamese pork roll)", "Cha gio (Spring rolls)",
        "Thit nuong (Grilled meat)", "Dua leo (Cucumber)", "Rau (Vegetables)",
    },
    "Banh mi (Vietnamese baguette sandwich)": {
        "Thit heo (Pork)", "Thit nuong (Grilled meat)", "Heo quay (Roast pork)",
        "Thit ga (Chicken)", "Cha (Vietnamese pork roll)", "Trung (Egg)",
        "Dua leo (Cucumber)", "Dua chua (Pickled vegetables)", "Rau (Vegetables)",
    },
    "Banh xeo (Vietnamese sizzling pancake)": {
        "Tom (Shrimp)", "Thit heo (Pork)", "Rau (Vegetables)", "Dua leo (Cucumber)",
    },
    "Banh trang tron (Rice paper salad)": {
        "Trung (Egg)", "Thit bo (Beef)", "Rau (Vegetables)",
    },
    "Banh beo (Vietnamese savory steamed rice cake)": {
        "Tom (Shrimp)", "Cha (Vietnamese pork roll)",
    },
}

_CALIBRATED_SCALE_SOURCES = ("aruco_marker", "checkerboard")


# ── Lazy Model Caches & Warmup ────────────────────────────────────────
_MODEL_LOCK = threading.RLock()
_WARMUP_LOCK = threading.Lock()
_WARMUP_STARTED = False
_WARMUP_STATUS: Dict[str, str] = {}
_MODELS_CACHE: Dict[str, Any] = {}
_QWEN_CACHE: Dict[str, Any] = {}


def _resolve_model_weight(local_path: str, hf_filename: str) -> str:
    """Ưu tiên dùng weights tại chỗ; fallback tải từ Hugging Face Model Hub minhunhooo/vietfood67-object-detection."""
    if os.path.exists(local_path):
        return local_path
    repo_id = os.environ.get("HF_DETECTION_REPO", "minhunhooo/vietfood67-object-detection").strip()
    if repo_id:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore

            return hf_hub_download(repo_id=repo_id, filename=hf_filename)
        except Exception as e:
            print(f"[ModelHub] Không tải được '{hf_filename}' từ '{repo_id}': {e}")
    return local_path


def get_yolo_v10():
    with _MODEL_LOCK:
        if "v10" not in _MODELS_CACHE:
            p_pt = _resolve_model_weight(
                "./model/yolov10/YOLOv10b_VietFood67_SGD_new_bigger.pt",
                "YOLOv10b_VietFood67_SGD_new_bigger.pt",
            )
            p_onnx = _resolve_model_weight("./model/yolov26/best.onnx", "best.onnx")
            if os.path.exists(p_pt):
                m = YOLO(p_pt)
                m.overrides["device"] = "cpu"
                _MODELS_CACHE["v10"] = m
            elif os.path.exists(p_onnx):
                _MODELS_CACHE["v10"] = YOLO(p_onnx, task="detect")
            else:
                raise FileNotFoundError(f"Không tìm thấy model tại '{p_pt}' hoặc '{p_onnx}'")
        return _MODELS_CACHE["v10"]


def _vision_device() -> str:
    """Trên ZeroGPU Space giữ các model thị giác (YOLO/MobileSAM/Depth) chạy CPU ổn định,
    không khởi tạo CUDA context ở process chính và không tiêu tốn quota ZeroGPU."""
    if IS_ZEROGPU:
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_yolo_v26_onnx():
    with _MODEL_LOCK:
        if "v26" not in _MODELS_CACHE:
            p_onnx = _resolve_model_weight("./model/yolov26/best.onnx", "best.onnx")
            if os.path.exists(p_onnx):
                try:
                    m26 = YOLO(p_onnx, task="detect")
                    if hasattr(m26, "overrides") and isinstance(m26.overrides, dict):
                        m26.overrides["device"] = "cpu"
                    _MODELS_CACHE["v26"] = m26
                except Exception as e:
                    print(f"[Ensemble] Không nạp được YOLO26m ONNX: {e}")
                    _MODELS_CACHE["v26"] = None
            else:
                _MODELS_CACHE["v26"] = None
        return _MODELS_CACHE["v26"]


def _get_volume_pipeline(backend: str):
    """Tạo hoặc tái sử dụng FoodVolumePipeline theo device hiện hành (an toàn đa luồng)."""
    device = _vision_device()
    key = f"vol_{backend}_{device}"
    with _MODEL_LOCK:
        if key not in _MODELS_CACHE:
            from depth_estimation import DepthEstimator
            from food_segmentation import MobileSAMSegmenter, SAM2Segmenter
            from food_volume_pipeline import FoodVolumePipeline

            pipe = FoodVolumePipeline()
            if backend == "sam2":
                pipe._segmenter = SAM2Segmenter(device=device)
            else:
                pipe._segmenter = MobileSAMSegmenter(device=device)
            pipe._depth_estimator = DepthEstimator(device=device)
            _MODELS_CACHE[key] = pipe
        return _MODELS_CACHE[key]


def _warmup_worker() -> None:
    """Tải sẵn toàn bộ model thị giác (YOLO + MobileSAM + Depth) vào RAM (CPU-only)."""
    t_start = time.time()
    steps = [
        ("v10", lambda: get_yolo_v10()),
        ("v26", lambda: get_yolo_v26_onnx()),
    ]
    for name, fn in steps:
        try:
            res = fn()
            _WARMUP_STATUS[name] = "ready" if res is not None else "unavailable"
        except Exception as e:
            _WARMUP_STATUS[name] = f"error: {e}"

    try:
        pipe = _get_volume_pipeline("mobilesam")
        pipe._depth_estimator._load_model()
        _WARMUP_STATUS["depth"] = "ready" if pipe._depth_estimator.is_available else "unavailable"
        _WARMUP_STATUS["mobilesam"] = "ready" if pipe._segmenter.is_available else "unavailable"
    except Exception as e:
        _WARMUP_STATUS["depth"] = f"lazy ({e})"
        _WARMUP_STATUS["mobilesam"] = f"lazy ({e})"

    _WARMUP_STATUS["qwen"] = "ready" if _QWEN_CACHE.get("model") is not None else "fallback"
    print(f"[Warmup] Hoàn tất trong {time.time() - t_start:.1f}s: {_WARMUP_STATUS}", flush=True)


def start_background_warmup() -> None:
    """Kích hoạt luồng nền tải trước mô hình (chạy 1 lần khi Gradio Space khởi động)."""
    global _WARMUP_STARTED
    with _WARMUP_LOCK:
        if _WARMUP_STARTED:
            return
        _WARMUP_STARTED = True
    threading.Thread(target=_warmup_worker, name="fooddetector-warmup", daemon=True).start()


# Nếu chạy trên Hugging Face ZeroGPU, nạp sẵn cấu trúc Qwen/Qwen3.5-4B ở global scope
if ENABLE_QWEN_ZEROGPU:
    try:
        import transformers  # type: ignore

        _qwen_cls = getattr(transformers, "AutoModelForMultimodalLM", None) or getattr(
            transformers, "AutoModelForImageTextToText", None
        )
        _QWEN_ID = os.environ.get("HF_QWEN_MODEL", "Qwen/Qwen3.5-4B")
        _QWEN_CACHE["processor"] = transformers.AutoProcessor.from_pretrained(_QWEN_ID)
        _QWEN_CACHE["model"] = _qwen_cls.from_pretrained(_QWEN_ID, dtype=torch.bfloat16)
        _QWEN_CACHE["id"] = _QWEN_ID
    except Exception as _qe:
        print(f"[Qwen ZeroGPU] Khởi tạo bị hoãn / fallback sang API: {_qe}")
        _QWEN_CACHE.clear()


# ── Helpers (tương đương 100% với utils.py) ──────────────────────────
def get_secret(key: str) -> str:
    return os.environ.get(key, "").strip()


def resolve_llm_backend(preferred: str = "Tự động") -> str:
    """Xác định backend AI tư vấn khả dụng theo cấu hình môi trường."""
    if preferred and preferred != "Tự động":
        return preferred

    if _QWEN_CACHE.get("model") is not None and (IS_ZEROGPU or torch.cuda.is_available()):
        return "Qwen3.5-4B (ZeroGPU)"

    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=1.2)
        if r.status_code == 200 and r.json().get("models"):
            return "Ollama (Local)"
    except Exception:
        pass

    if get_secret("HF_TOKEN"):
        return "Hugging Face API"
    if get_secret("GEMINI_API_KEY"):
        return "Gemini"
    if get_secret("OPENROUTER_API_KEY"):
        return "OpenRouter"
    if get_secret("CEREBRAS_API_KEY"):
        return "Cerebras"
    if get_secret("CLOUDFLARE_ACCOUNT_ID") and get_secret("CLOUDFLARE_API_TOKEN"):
        return "Cloudflare"
    return "Rule Engine (Offline)"


def llm_status_text(preferred: str = "Tự động") -> str:
    backend = resolve_llm_backend(preferred)
    if backend == "Qwen3.5-4B (ZeroGPU)":
        return f"Sẵn sàng · {_QWEN_CACHE.get('id', 'Qwen/Qwen3.5-4B')} (ZeroGPU)"
    if backend == "Ollama (Local)":
        return "Sẵn sàng · Ollama Local"
    if backend in ("Hugging Face API", "Gemini", "OpenRouter", "Cerebras", "Cloudflare"):
        return f"Sẵn sàng · {backend}"
    return "Chế độ Quy tắc Dinh dưỡng (chưa có GPU/API Key)"


def sidebar_html(profile: Dict[str, Any], rda: Dict[str, float]) -> str:
    bmi = calculate_bmi(profile["weight"], profile["height"])
    bmr, tdee, _ = calculate_daily_energy_target(profile)
    sex_vi = SEX_VI.get(profile["sex"], "Nam")
    goal_vi = GOAL_VI.get(profile["goal"], "Giữ cân")
    full_name = profile.get("full_name", profile.get("name", "")).strip()
    name_html = (
        f'<div style="font-size:12.5px;color:#FAF5EE;font-weight:700;margin-bottom:3px;">'
        f'👤 {full_name}</div>'
        if full_name
        else ""
    )
    return ui._compact(f"""
    <div class="sidebar-brand">
        <span class="brand-badge">🍜</span>
        <div class="sidebar-brand-name">FoodDetector
            <small>Nhận diện món Việt · Đo lường dinh dưỡng</small>
        </div>
    </div>
    <div class="sidebar-stat-row">
        <div class="sidebar-stat"><span class="v">{bmi:.1f}</span><span class="l">BMI</span></div>
        <div class="sidebar-stat"><span class="v">{tdee:.0f}</span><span class="l">TDEE (kcal)</span></div>
        <div class="sidebar-stat"><span class="v">{rda["Calories"]:.0f}</span><span class="l">Mục tiêu</span></div>
    </div>
    {name_html}
    <div style="font-size:11.5px;color:var(--text-faint);margin-bottom:10px;">
        {sex_vi} · {profile["age"]} tuổi · {profile["weight"]:g} kg · {profile["height"]:g} cm · {goal_vi}
    </div>
    <hr style="margin:10px 0;">
    <div style="font-size:11.5px;color:var(--text-faint);line-height:1.55;">
        {ui.MEDICAL_DISCLAIMER}
    </div>
    <div style="margin-top:12px;font-size:11.5px;color:var(--text-faint);">
        🍜 FoodDetector — Khóa luận tốt nghiệp<br>
        <a href="{ui.GITHUB_URL}" target="_blank">Mã nguồn trên GitHub</a>
    </div>
    """)


# ── Tab 1: Health Profile + Charts + PDF ──────────────────────────────
def _build_health_context(
    full_name: str,
    age: Any,
    sex_label: str,
    weight: Any,
    height: Any,
    activity_label: str,
    goal_label: str,
    user_note: str,
    state: Optional[Dict[str, Any]],
) -> Tuple[Dict[str, Any], float, float, float, Dict[str, float], str, Dict[str, Any]]:
    """Chuẩn hóa thông số thể trạng (an toàn khi người dùng đang gõ dở) và tính BMI/BMR/TDEE/RDA."""
    prev_prof = (state or {}).get("user_profile") or {}
    sex = "male" if sex_label == "Nam" else "female"
    activity = float(ACTIVITY_MAP.get(activity_label, prev_prof.get("activity_factor", 1.2)))
    goal = GOAL_MAP.get(goal_label, prev_prof.get("goal", "maintain"))

    def _safe_num(val: Any, fallback: float, lo: float, hi: float) -> float:
        try:
            if val is None or (isinstance(val, str) and not val.strip()):
                return fallback
            num = float(val)
            if not (lo <= num <= hi):
                return fallback
            return num
        except (TypeError, ValueError):
            return fallback

    safe_age = int(round(_safe_num(age, float(prev_prof.get("age", 25)), 1, 120)))
    safe_weight = _safe_num(weight, float(prev_prof.get("weight", 65.0)), 1.0, 300.0)
    safe_height = _safe_num(height, float(prev_prof.get("height", 170.0)), 50.0, 250.0)

    profile = {
        "full_name": (full_name or "").strip(),
        "age": safe_age,
        "sex": sex,
        "weight": safe_weight,
        "height": safe_height,
        "activity_factor": activity,
        "goal": goal,
        "note": (user_note or "").strip(),
    }
    bmi = calculate_bmi(profile["weight"], profile["height"])
    bmr, tdee, _ = calculate_daily_energy_target(profile)
    rda = compute_rda(profile, tdee)
    bmi_label, _ = ui.bmi_classify(bmi)

    new_state = dict(state or {})
    new_state["user_profile"] = profile
    new_state["user_rda"] = rda
    return profile, bmi, bmr, tdee, rda, bmi_label, new_state


def _render_health_visuals(
    profile: Dict[str, Any],
    bmi: float,
    bmr: float,
    tdee: float,
    rda: Dict[str, float],
    bmi_label: str,
) -> Tuple[str, str, str, Any, str]:
    goal = profile["goal"]
    kpi_html = ui.kpi_row([
        ui.kpi_card("BMI", f"{bmi:.1f}", unit="kg/m²", sub=f"Phân loại: {bmi_label}", icon="⚖️", accent="amber"),
        ui.kpi_card("TDEE", f"{tdee:.0f}", unit="kcal/ngày", sub="Tổng năng lượng tiêu hao", icon="🔥", accent="red"),
        ui.kpi_card("Calo mục tiêu", f"{rda['Calories']:.0f}", unit="kcal/ngày", sub=f"Mục tiêu: {GOAL_VI[goal]}", icon="🎯", accent="green"),
    ]) + ui.kpi_row([
        ui.kpi_card("Protein mục tiêu", f"{rda['Protein']:.0f}", unit="g/ngày", sub="1.6 g/kg cân nặng", icon="🍗", accent="blue"),
        ui.kpi_card("Chất béo", f"{rda['Fat']:.0f}", unit="g/ngày", sub="25% năng lượng", icon="🥑", accent="purple"),
        ui.kpi_card("Đường (giới hạn)", f"{rda['Sugar']:.0f}", unit="g/ngày", sub="khuyến nghị tối đa", icon="🍬", accent="teal"),
        ui.kpi_card("Muối (giới hạn)", f"{rda['Salt']:.0f}", unit="g/ngày", sub="khuyến nghị tối đa", icon="🧂", accent="red"),
    ])

    bmi_html = (
        f'<div class="result-panel"><div class="section-title">📏 Thước đo BMI</div>'
        f'{ui.bmi_gauge(bmi)}</div>'
    )
    macro_html = ui.macro_target_panel(rda, rda["Calories"])
    proj_fig = ui.weight_projection_fig(profile["weight"], profile["height"], goal)

    display_name = profile["full_name"] or "Khách hàng / Người dùng"
    carb_g = max(0.0, (rda["Calories"] * 0.55) / 4.0)
    callout_html = (
        f'<div class="pdf-callout"><div>'
        f'<div class="pdf-callout-title">📄 Phiếu Thông Tin & Nhu Cầu Dinh Dưỡng Cá Nhân — {display_name}</div>'
        f'<div class="pdf-callout-sub">'
        f'Bao gồm hồ sơ thể trạng (BMI {bmi:.1f} · BMR {bmr:.0f} · TDEE {tdee:.0f} kcal), '
        f'bảng nhu cầu hằng ngày ({rda["Calories"]:.0f} kcal · {rda["Protein"]:.0f}g đạm · '
        f'{carb_g:.0f}g carb · {rda["Fat"]:.0f}g béo · RNI 2016) và phân bổ 4 bữa ăn.'
        f'</div></div></div>'
    )
    return sidebar_html(profile, rda), kpi_html, bmi_html + macro_html, proj_fig, callout_html


def compute_health_live(
    full_name: str,
    age: Any,
    sex_label: str,
    weight: Any,
    height: Any,
    activity_label: str,
    goal_label: str,
    user_note: str,
    state: Optional[Dict[str, Any]],
) -> Tuple[str, str, str, Any, str, Dict[str, Any]]:
    """Cập nhật tức thì Sidebar, KPI, BMI, Macro và biểu đồ 12 tuần khi người dùng nhập liệu."""
    profile, bmi, bmr, tdee, rda, bmi_label, new_state = _build_health_context(
        full_name, age, sex_label, weight, height, activity_label, goal_label, user_note, state
    )
    sb_html, kpi_html, bmi_macro_html, proj_fig, callout_html = _render_health_visuals(
        profile, bmi, bmr, tdee, rda, bmi_label
    )
    return sb_html, kpi_html, bmi_macro_html, proj_fig, callout_html, new_state


def compute_health_pdf(
    full_name: str,
    age: Any,
    sex_label: str,
    weight: Any,
    height: Any,
    activity_label: str,
    goal_label: str,
    user_note: str,
    state: Optional[Dict[str, Any]],
) -> str:
    """Tạo lại tệp PDF cá nhân theo thông số hiện hành."""
    profile, bmi, bmr, tdee, rda, bmi_label, _ = _build_health_context(
        full_name, age, sex_label, weight, height, activity_label, goal_label, user_note, state
    )
    pdf_bytes = generate_health_profile_pdf(
        profile=profile,
        bmi=bmi,
        bmi_label=bmi_label,
        bmr=bmr,
        tdee=tdee,
        user_rda=rda,
        goal_vi=GOAL_VI,
        sex_vi=SEX_VI,
        activity_vi=ACTIVITY_VI,
    )
    safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", profile["full_name"]).strip("_") or "CaNhan"
    pdf_name = f"Phieu_Dinh_Duong_{safe_slug}_{datetime.datetime.now().strftime('%Y%m%d')}.pdf"
    pdf_path = os.path.join(tempfile.gettempdir(), pdf_name)
    with open(pdf_path, "wb") as f:
        f.write(pdf_bytes)
    return pdf_path


def compute_health_dashboard(
    full_name: str,
    age: Any,
    sex_label: str,
    weight: Any,
    height: Any,
    activity_label: str,
    goal_label: str,
    state: Optional[Dict[str, Any]],
    user_note: str = "",
) -> Tuple[str, str, str, Any, str, str, str, Dict[str, Any]]:
    profile, bmi, bmr, tdee, rda, bmi_label, new_state = _build_health_context(
        full_name, age, sex_label, weight, height, activity_label, goal_label, user_note, state
    )
    sb_html, kpi_html, bmi_macro_html, proj_fig, callout_html = _render_health_visuals(
        profile, bmi, bmr, tdee, rda, bmi_label
    )
    pdf_path = compute_health_pdf(
        full_name, age, sex_label, weight, height, activity_label, goal_label, user_note, state
    )
    display_name = profile["full_name"] or "Khách hàng"
    return (
        sb_html,
        kpi_html,
        bmi_macro_html,
        proj_fig,
        callout_html,
        pdf_path,
        ui.status_pill(f"Đã cập nhật · {display_name} · Calo mục tiêu {rda['Calories']:.0f} kcal"),
        new_state,
    )


# ── Detection + Volume Core Helpers ───────────────────────────────────
def _new_total_nutrition() -> Dict[str, float]:
    return {"Calories": 0.0, "Protein": 0.0, "Carbs": 0.0, "Fat": 0.0, "Saturates": 0.0, "Sugar": 0.0, "Salt": 0.0}


def get_nutri_score_color(nutrient: str, value: Optional[float], serving_type: str) -> Tuple[str, str]:
    if value is None:
        return COLOR_LOW, "—"
    thresholds = _NUTRI_THRESHOLDS["per_100g"] if serving_type == "per 100g" else _NUTRI_THRESHOLDS["portion"]
    limits = thresholds.get(nutrient)
    if limits is None:
        return COLOR_LOW, "—"
    low, medium = limits
    if value < low:
        return COLOR_LOW, "Low"
    if value < medium:
        return COLOR_MEDIUM, "Medium"
    return COLOR_HIGH, "High"


def _nutri_chip(nutrient: str, value: Optional[float], color: str, desc: str) -> str:
    unit = "kcal" if nutrient == "Calories" else "g"
    value_str = "—" if value is None else f"{value:.1f} {unit}"
    return ui.traffic_chip(nutrient, value_str, desc, color)


def _totals_kpi_row(total_nutrition: Dict[str, float], std: Optional[Dict[str, float]] = None) -> str:
    def _std(k):
        return f"{std[k]:.1f}" if std and std.get(k) else ""
    return ui.kpi_row([
        ui.kpi_card("Calo", f"{total_nutrition['Calories']:.1f}", unit="kcal", std=_std("Calories"), icon="🔥", accent="amber"),
        ui.kpi_card("Protein", f"{total_nutrition.get('Protein', 0):.1f}", unit="g", std=_std("Protein"), icon="🍗", accent="blue"),
        ui.kpi_card("Carb", f"{total_nutrition.get('Carbs', 0):.1f}", unit="g", std=_std("Carbs"), icon="🍚", accent="teal"),
        ui.kpi_card("Chất béo", f"{total_nutrition['Fat']:.1f}", unit="g", std=_std("Fat"), icon="🥑", accent="purple"),
        ui.kpi_card("Bão hòa", f"{total_nutrition['Saturates']:.1f}", unit="g", std=_std("Saturates"), icon="🥓", accent="red"),
        ui.kpi_card("Đường", f"{total_nutrition['Sugar']:.1f}", unit="g", std=_std("Sugar"), icon="🍬", accent="green"),
        ui.kpi_card("Muối", f"{total_nutrition['Salt']:.1f}", unit="g", std=_std("Salt"), icon="🧂", accent="red"),
    ])


def _nms_class_aware(boxes, scores, classes, iou_thr=0.55):
    keep = []
    for c in np.unique(classes):
        idx = np.where(classes == c)[0]
        order = idx[np.argsort(-scores[idx])]
        while len(order):
            i = int(order[0])
            keep.append(i)
            if len(order) == 1:
                break
            rest = order[1:]
            ax1, ay1, ax2, ay2 = boxes[i]
            ix1 = np.maximum(ax1, boxes[rest, 0])
            iy1 = np.maximum(ay1, boxes[rest, 1])
            ix2 = np.minimum(ax2, boxes[rest, 2])
            iy2 = np.minimum(ay2, boxes[rest, 3])
            inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
            area_i = max((ax2 - ax1) * (ay2 - ay1), 1e-9)
            area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
            ious = inter / np.maximum(area_i + area_r - inter, 1e-9)
            order = rest[ious <= iou_thr]
    return np.array(keep, dtype=int)


def _suppress_cross_class_duplicates(boxes, scores, classes, iou_thr):
    n = len(boxes)
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    suppressed = np.zeros(n, dtype=bool)
    keep, records = [], []
    for i in order:
        i = int(i)
        if suppressed[i]:
            continue
        keep.append(i)
        ax1, ay1, ax2, ay2 = boxes[i]
        area_i = max((ax2 - ax1) * (ay2 - ay1), 1e-9)
        for j in order:
            j = int(j)
            if j == i or suppressed[j] or classes[j] == classes[i]:
                continue
            ix1, iy1 = max(ax1, boxes[j][0]), max(ay1, boxes[j][1])
            ix2, iy2 = min(ax2, boxes[j][2]), min(ay2, boxes[j][3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_j = max((boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1]), 1e-9)
            iou = inter / max(area_i + area_j - inter, 1e-9)
            if iou >= iou_thr:
                suppressed[j] = True
                records.append({
                    "class_name": class_names[int(classes[j])]["name"],
                    "confidence": float(scores[j]),
                    "bbox": [float(v) for v in boxes[j]],
                    "kept_class": class_names[int(classes[i])]["name"],
                    "kept_confidence": float(scores[i]),
                    "iou": float(iou),
                    "reason": "cross_class_duplicate",
                })
    return np.array(sorted(keep), dtype=int), records


def predict_with_dual_preresize(model, pil_image: Image.Image, conf: float, imgsz: int = 640):
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    w, h = pil_image.size
    stretch_img = pil_image.resize((imgsz, imgsz), Image.BILINEAR)
    r = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    pad_x, pad_y = (imgsz - nw) // 2, (imgsz - nh) // 2
    letter_img = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
    letter_img.paste(pil_image.resize((nw, nh), Image.BILINEAR), (pad_x, pad_y))

    prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        res_s = model.predict(stretch_img, conf=conf, imgsz=imgsz, half=False, verbose=False)[0]
        res_l = model.predict(letter_img, conf=conf, imgsz=imgsz, half=False, verbose=False)[0]
    finally:
        now_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        if now_cvd != prev_cvd:
            if prev_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd

    def _data(res):
        d = res.boxes.data if res.boxes is not None else None
        if d is None:
            return np.zeros((0, 6), dtype=np.float32)
        return d.cpu().numpy() if hasattr(d, "cpu") else np.asarray(d)

    ds, dl = _data(res_s), _data(res_l)
    xyxy_s = ds[:, :4].copy()
    xyxy_s[:, [0, 2]] *= w / float(imgsz)
    xyxy_s[:, [1, 3]] *= h / float(imgsz)
    xyxy_l = dl[:, :4].copy()
    xyxy_l[:, [0, 2]] = (xyxy_l[:, [0, 2]] - pad_x) / r
    xyxy_l[:, [1, 3]] = (xyxy_l[:, [1, 3]] - pad_y) / r

    cross_records = []
    if len(ds) + len(dl):
        xyxy = np.concatenate([xyxy_s, xyxy_l], axis=0)
        extra = np.concatenate([ds[:, 4:], dl[:, 4:]], axis=0)
        keep = _nms_class_aware(xyxy, extra[:, 0], extra[:, 1])
        enabled = bool(getattr(pc, "CROSS_CLASS_SUPPRESS_ENABLED", True))
        thr = float(getattr(pc, "CROSS_CLASS_SUPPRESS_IOU", 0.70))
        if enabled and thr > 0:
            keep_sub, cross_records = _suppress_cross_class_duplicates(
                xyxy[keep], extra[keep, 0], extra[keep, 1], thr
            )
            keep = keep[keep_sub]
        boxes6 = torch.from_numpy(np.concatenate([xyxy[keep], extra[keep]], axis=1).astype(np.float32))
    else:
        boxes6 = torch.zeros((0, 6), dtype=torch.float32)

    orig_bgr = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
    merged = Results(orig_img=orig_bgr, path=res_s.path, names=res_s.names, boxes=boxes6, speed=res_s.speed)
    merged.suppressed_cross_class = cross_records
    return [merged]


def _box_iou_xyxy(a, b) -> float:
    ix1, iy1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    ix2, iy2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(area_a + area_b - inter, 1e-9)


def predict_with_ensemble(model_v10, pil_image, conf, model_v26=None, imgsz=640):
    r10_list = predict_with_dual_preresize(model_v10, pil_image, conf, imgsz=imgsz)
    if model_v26 is None:
        return r10_list
    r26_list = predict_with_dual_preresize(model_v26, pil_image, conf, imgsz=imgsz)
    r10, r26 = r10_list[0], r26_list[0]

    def _to_np(res):
        d = res.boxes.data if res.boxes is not None else None
        if d is None or len(d) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return d.cpu().numpy() if hasattr(d, "cpu") else np.asarray(d, dtype=np.float32)

    d10, d26 = _to_np(r10), _to_np(r26)
    pairs = []
    for i in range(len(d10)):
        for j in range(len(d26)):
            iou = _box_iou_xyxy(d10[i, :4], d26[j, :4])
            if iou >= 0.50:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_i, used_j, match_j_for_i = set(), set(), {}
    for _, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            match_j_for_i[i] = j

    fused = []
    for i in range(len(d10)):
        row = d10[i].copy()
        if i in match_j_for_i and d26[match_j_for_i[i]][4] > row[4]:
            b = d26[match_j_for_i[i]]
            row[4], row[5] = b[4], b[5]
        fused.append(row)
    for j in range(len(d26)):
        if j not in used_j and d26[j, 4] >= conf:
            fused.append(d26[j].copy())

    cross_records = list(getattr(r10, "suppressed_cross_class", []) or [])
    if fused:
        arr = np.stack(fused, axis=0).astype(np.float32)
        enabled = bool(getattr(pc, "CROSS_CLASS_SUPPRESS_ENABLED", True))
        thr = float(getattr(pc, "CROSS_CLASS_SUPPRESS_IOU", 0.70))
        if enabled and thr > 0 and len(arr) > 1:
            keep_sub, extra_cross = _suppress_cross_class_duplicates(arr[:, :4], arr[:, 4], arr[:, 5], thr)
            arr = arr[keep_sub]
            cross_records.extend(extra_cross)
        boxes6 = torch.from_numpy(arr)
    else:
        boxes6 = torch.zeros((0, 6), dtype=torch.float32)

    merged = Results(orig_img=r10.orig_img, path=r10.path, names=r10.names, boxes=boxes6, speed=r10.speed)
    merged.suppressed_cross_class = cross_records
    return [merged]


def _run_detector(pil_img: Image.Image, conf: float, use_ensemble: bool):
    v_dev = _vision_device()
    m10 = get_yolo_v10()
    if hasattr(m10, "overrides") and isinstance(m10.overrides, dict):
        m10.overrides["device"] = v_dev
    if use_ensemble:
        m26 = get_yolo_v26_onnx()
        if m26 is not None:
            if hasattr(m26, "overrides") and isinstance(m26.overrides, dict):
                m26.overrides["device"] = "cpu"
            return predict_with_ensemble(m10, pil_img, conf, model_v26=m26)
    return predict_with_dual_preresize(m10, pil_img, conf)


def _bbox_area(b) -> float:
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1])) if b and len(b) >= 4 else 0.0


def _bbox_containment(child_b, parent_b) -> float:
    ca = _bbox_area(child_b)
    if ca <= 0.0 or not parent_b or len(parent_b) < 4:
        return 0.0
    ix1, iy1 = max(float(child_b[0]), float(parent_b[0])), max(float(child_b[1]), float(parent_b[1]))
    ix2, iy2 = min(float(child_b[2]), float(parent_b[2])), min(float(child_b[3]), float(parent_b[3]))
    return (max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)) / ca


def _absorb_contained_ingredients(raw_entries: List[Dict], containment_thr: float = 0.70) -> List[Dict]:
    n = len(raw_entries)
    if n <= 1:
        return [dict(e, contained_ingredients=list(e.get("contained_ingredients") or [])) for e in raw_entries]
    entries = [dict(e, contained_ingredients=list(e.get("contained_ingredients") or [])) for e in raw_entries]
    absorbed_by = {}
    for ci, child in enumerate(entries):
        c_bbox, c_area = child.get("bbox"), _bbox_area(child.get("bbox"))
        if c_area <= 0.0:
            continue
        best_parent, best_key = None, None
        for pi, parent in enumerate(entries):
            if pi == ci:
                continue
            allowed = COMPOSITE_DISH_INGREDIENTS.get(parent["class_name"])
            if not allowed or child["class_name"] not in allowed:
                continue
            p_area = _bbox_area(parent.get("bbox"))
            if p_area <= c_area or (child.get("has_volume") and not parent.get("has_volume")):
                continue
            cont = _bbox_containment(c_bbox, parent.get("bbox"))
            if cont < containment_thr:
                continue
            cand_key = (cont, parent.get("conf", 0), p_area)
            if best_key is None or cand_key > best_key:
                best_key, best_parent = cand_key, (pi, cont)
        if best_parent is not None:
            absorbed_by[ci] = best_parent

    def _root_parent(idx: int) -> int:
        cur, seen = idx, set()
        while cur in absorbed_by and cur not in seen:
            seen.add(cur)
            cur = absorbed_by[cur][0]
        return cur

    for ci, (pi, cont) in absorbed_by.items():
        root_pi = _root_parent(pi)
        child = entries[ci]
        entries[root_pi]["contained_ingredients"].append({
            "class_name": child["class_name"],
            "conf": child["conf"],
            "containment": round(float(cont), 3),
            "bbox": child.get("bbox"),
            "has_volume": bool(child.get("has_volume")),
            "mass_g": child.get("mass_g"),
            "volume_cm3": child.get("volume_cm3"),
            "calories": (child.get("nutrition") or {}).get("Calories"),
        })
    return [entries[i] for i in range(n) if i not in absorbed_by]


def _group_yolo_entries_by_class(raw_entries: List[Dict]) -> List[Dict]:
    grouped_map, ordered_keys = {}, []
    for entry in raw_entries:
        cn = entry["class_name"]
        if cn not in grouped_map:
            grouped_map[cn] = []
            ordered_keys.append(cn)
        grouped_map[cn].append(entry)

    merged_list = []
    for cname in ordered_keys:
        parts = grouped_map[cname]
        count = len(parts)
        if count == 1:
            p = parts[0]
            merged_list.append({
                "class_name": cname, "display_name": cname, "count": 1,
                "conf": p["conf"], "serving": p["serving"],
                "nutrition": dict(p["nutrition"]),
                "nutrition_std": dict(p["nutrition_std"]) if p["nutrition_std"] else None,
                "has_volume": p["has_volume"], "volume_cm3": p["volume_cm3"],
                "mass_g": p["mass_g"], "mass_std_g": p["mass_std_g"],
                "confidence_level": p["confidence_level"], "estimation_method": p["estimation_method"],
                "thumbs": [p["thumb_html"]] if p.get("thumb_html") else [],
                "warnings": list(p.get("warnings") or []),
                "contained_ingredients": list(p.get("contained_ingredients") or []),
                "parts": parts,
            })
            continue

        agg_nutr, agg_std_sq, has_std = {}, {}, False
        for p in parts:
            for k, v in p["nutrition"].items():
                if v is not None:
                    agg_nutr[k] = round(agg_nutr.get(k, 0.0) + float(v), 2)
            if p.get("nutrition_std"):
                has_std = True
                for k, sv in p["nutrition_std"].items():
                    if sv is not None:
                        agg_std_sq[k] = agg_std_sq.get(k, 0.0) + float(sv) ** 2
        agg_std = {k: round(v ** 0.5, 2) for k, v in agg_std_sq.items()} if has_std else None
        vol_parts = [p for p in parts if p["has_volume"]]
        any_vol = len(vol_parts) > 0
        total_vol = sum(p["volume_cm3"] for p in vol_parts) if any_vol else None
        total_mass = sum(p["mass_g"] for p in vol_parts) if any_vol else None
        total_mass_std = (sum(p["mass_std_g"] ** 2 for p in vol_parts) ** 0.5) if any_vol else None
        _rank = {"low": 0, "medium": 1, "high": 2}
        conf_level = min((p["confidence_level"] or "medium" for p in vol_parts), key=lambda x: _rank.get(x, 1)) if vol_parts else None
        est_method = ", ".join(sorted({p["estimation_method"] for p in vol_parts if p["estimation_method"]})) if vol_parts else ""
        if len(vol_parts) == count:
            serving = f"gộp {count} phần · khẩu phần ước lượng {total_mass:.0f} ± {total_mass_std:.0f} g"
        elif any_vol:
            serving = f"gộp {count} phần ({len(vol_parts)} ước lượng thể tích, {count - len(vol_parts)} tham chiếu)"
        else:
            serving = f"gộp {count} × {ui.vi_serving(parts[0]['serving'])}"

        seen_w, dedup_w, all_contained = set(), [], []
        for p in parts:
            for w in (p.get("warnings") or []):
                wc = w.replace("⚠", "").strip()
                if wc and wc not in seen_w:
                    seen_w.add(wc)
                    dedup_w.append(wc)
            all_contained.extend(p.get("contained_ingredients") or [])

        merged_list.append({
            "class_name": cname, "display_name": f"{cname} ×{count}", "count": count,
            "conf": int(round(sum(p["conf"] for p in parts) / float(count))),
            "serving": serving, "nutrition": agg_nutr, "nutrition_std": agg_std,
            "has_volume": any_vol, "volume_cm3": total_vol, "mass_g": total_mass,
            "mass_std_g": total_mass_std, "confidence_level": conf_level,
            "estimation_method": est_method,
            "thumbs": [p["thumb_html"] for p in parts if p.get("thumb_html")],
            "warnings": dedup_w, "contained_ingredients": all_contained, "parts": parts,
        })
    return merged_list


def _run_volume_for_image(vol_src: Image.Image, detected, backend: str):
    """Chạy FoodVolumePipeline trực tiếp (dùng GPU bên trong @spaces.GPU hoặc CPU local)."""
    import volume_integration

    v_dets = volume_integration.extract_yolo_detections(detected, class_names, bbox_scale=None, min_confidence=0.0)
    if not v_dets:
        return None
    vol_rgb = np.asarray(vol_src.convert("RGB"))
    pipe = _get_volume_pipeline(backend)
    pipe_res = pipe.analyze(vol_rgb, v_dets, generate_visualizations=True)
    return pipe_res


def _crop_to_b64(img_np: np.ndarray, box_xyxy) -> str:
    h, w = img_np.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box_xyxy[:4]]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return ""
    crop_rgb = cv2.cvtColor(img_np[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    buf = io.BytesIO()
    Image.fromarray(crop_rgb).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _render_seg_crop_b64(img_rgb: np.ndarray, mask: np.ndarray, bbox) -> str:
    h, w = img_rgb.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return ""
    overlay = img_rgb[y1:y2, x1:x2].copy()
    sub_mask = mask[y1:y2, x1:x2]
    tint = overlay.copy()
    tint[sub_mask] = (254, 197, 28)
    overlay = cv2.addWeighted(tint, 0.32, overlay, 0.68, 0)
    buf = io.BytesIO()
    Image.fromarray(overlay).save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _find_est(ests, bbox):
    best, best_iou = None, 0.0
    for est in ests:
        iou = _box_iou_xyxy(bbox, est.bbox)
        if iou > best_iou:
            best, best_iou = est, iou
    return best if best_iou > 0.5 else None


def _single_scan_core_impl(pil_img: Image.Image, conf: float, use_ensemble: bool, seg_backend: str):
    """Lõi nhận diện YOLO + phân đoạn 3D Depth (khớp giới hạn 2000px của localhost)."""
    pil_upright = ImageOps.exif_transpose(pil_img.convert("RGB"))
    vol_src = pil_upright.copy()
    vol_src.thumbnail((2000, 2000))

    t0 = time.time()
    detected = _run_detector(vol_src, conf, use_ensemble)
    yolo_s = time.time() - t0

    boxes = detected[0].boxes
    vol_res, vol_s, vol_err = None, None, None
    if boxes is not None and len(boxes) > 0:
        t1 = time.time()
        try:
            vol_res = _run_volume_for_image(vol_src, detected, seg_backend)
        except Exception as e:
            vol_err = str(e)
            vol_res = None
        vol_s = time.time() - t1

    annot_rgb = detected[0].plot()[:, :, ::-1]
    return vol_src, detected, annot_rgb, vol_res, yolo_s, vol_s, vol_err


DEFAULT_CHAT_SUGGESTIONS = [
    "Món phở bò chứa bao nhiêu calo và protein?",
    "Gợi ý thực đơn cân bằng trong ngày với các món ăn Việt",
    "Bún chả và chả giò nên ăn kèm gì để không vượt calo?",
    "So sánh dinh dưỡng giữa Bún bò Huế và Cơm tấm",
]


def _short_dish_label(cname: str) -> str:
    """Rút gọn tên lớp VietFood67 (bỏ phần tiếng Anh trong ngoặc) để hiển thị gọn trên nút gợi ý."""
    clean = re.sub(r"\s*\([^)]*\)\s*", " ", str(cname or "")).strip()
    return clean or str(cname or "món vừa quét")


def build_chat_suggestions(state: Optional[Dict[str, Any]]) -> List[str]:
    """Sinh 4 câu hỏi gợi ý bám sát món vừa quét (nếu có) và mục tiêu calo/ngày của người dùng."""
    st_dict = state or {}
    profile = st_dict.get("user_profile") or {}
    rda = st_dict.get("user_rda") or {}
    goal_key = profile.get("goal", "maintain")
    goal_vi = GOAL_VI.get(goal_key, "Giữ cân")
    tgt_kcal = int(round(float(rda.get("Calories", 2000.0) or 2000.0)))
    tgt_prot = round(float(rda.get("Protein", 65.0) or 65.0), 1)

    last_dishes = st_dict.get("last_detected_dishes")
    last_nutri = st_dict.get("last_total_nutrition")
    if isinstance(last_dishes, dict) and last_dishes and isinstance(last_nutri, dict):
        names = [_short_dish_label(n) for n in last_dishes.keys()]
        dishes_str = ", ".join(names[:3]) + ("..." if len(names) > 3 else "")
        tot_kcal = int(round(float(last_nutri.get("Calories", 0.0) or 0.0)))
        tot_p = round(float(last_nutri.get("Protein", 0.0) or 0.0), 1)
        rem_kcal = max(0, tgt_kcal - tot_kcal)
        rem_p = max(0.0, round(tgt_prot - tot_p, 1))
        return [
            f"Phân tích món {dishes_str} vừa quét ({tot_kcal} kcal): trừ calo còn lại hôm nay ({rem_kcal} kcal) & gợi ý các món tiếp theo đủ mục tiêu",
            f"Món {dishes_str} ({tot_p:.1f}g đạm) có hợp mục tiêu {goal_vi} không? Cần bổ sung chất gì?",
            f"Gợi ý thực đơn các bữa còn lại trong ngày cho đủ {rem_kcal} kcal và {rem_p:.0f}g Protein",
            f"So sánh dinh dưỡng giữa {dishes_str} và các món Việt ít béo / giàu đạm hơn",
        ]

    return [
        "Món phở bò chứa bao nhiêu calo và protein?",
        f"Gợi ý thực đơn món Việt cả ngày cho mục tiêu {goal_vi} ({tgt_kcal} kcal)",
        "Cơm tấm sườn bì chả khoảng bao nhiêu calo và nên ăn kèm gì?",
        "So sánh dinh dưỡng giữa Bún bò Huế và Bún chả",
    ]


def chat_context_banner_html(state: Optional[Dict[str, Any]]) -> str:
    """Hiển thị thẻ ngữ cảnh bữa ăn vừa quét & ngân sách calo còn lại ngay trong Tab Tư vấn."""
    st_dict = state or {}
    profile = st_dict.get("user_profile") or {}
    rda = st_dict.get("user_rda") or {}
    goal_vi = GOAL_VI.get(profile.get("goal", "maintain"), "Giữ cân")
    tgt_kcal = int(round(float(rda.get("Calories", 2000.0) or 2000.0)))
    tgt_prot = round(float(rda.get("Protein", 65.0) or 65.0), 1)
    last_dishes = st_dict.get("last_detected_dishes")
    last_nutri = st_dict.get("last_total_nutrition")

    if isinstance(last_dishes, dict) and last_dishes and isinstance(last_nutri, dict):
        names = ", ".join(_short_dish_label(n) for n in last_dishes.keys())
        tot_kcal = int(round(float(last_nutri.get("Calories", 0.0) or 0.0)))
        tot_p = round(float(last_nutri.get("Protein", 0.0) or 0.0), 1)
        rem_kcal = max(0, tgt_kcal - tot_kcal)
        rem_p = max(0.0, round(tgt_prot - tot_p, 1))
        return (
            f'<div class="about-callout" style="margin-bottom:10px;">'
            f'<p style="margin:0 0 4px 0;">🍽️ <b>Bữa ăn đang nhớ từ Tab Quét:</b> {names} '
            f'(<code>{tot_kcal} kcal</code> · <code>{tot_p:.1f}g Protein</code>)</p>'
            f'<p style="margin:0;color:var(--text-muted);">'
            f'📐 <b>Phép trừ mục tiêu ({goal_vi}):</b> <code>{tgt_kcal} − {tot_kcal} = {rem_kcal} kcal</code> '
            f'còn lại trong ngày (còn thiếu <code>{rem_p:.1f}g</code> Protein) — bấm câu gợi ý đầu tiên bên dưới để <b>Qwen3.5-4B</b> gợi ý món tiếp theo.</p>'
            f'</div>'
        )
    return ui.chat_empty_hero()


def _scan_chat_pointer(count_dict: Optional[Dict[str, int]]) -> str:
    """Ghi chú 1 dòng ở cuối Tab Quét (tránh lặp lại bảng tóm tắt & thực đơn vốn thuộc Tab Tư vấn)."""
    if not count_dict:
        return ""
    names = ", ".join(_short_dish_label(n) for n in count_dict.keys())
    return (
        f"> 💡 Đã lưu bữa ăn (**{names}**) — chuyển sang tab **💬 Tư vấn dinh dưỡng** "
        f"để xem phân tích chi tiết và gợi ý các món ăn tiếp theo."
    )


def chat_ui_updates(state: Optional[Dict[str, Any]]):
    """Trả về (chat_hero_html, sug1_update, sug2_update, sug3_update, sug4_update)."""
    import gradio as gr

    sugs = build_chat_suggestions(state)
    if isinstance(state, dict):
        state["chat_suggestions"] = sugs
    return (
        chat_context_banner_html(state),
        gr.update(value=sugs[0]),
        gr.update(value=sugs[1]),
        gr.update(value=sugs[2]),
        gr.update(value=sugs[3]),
    )


def _gallery_update(items: List[Any]):
    """Hiển thị đủ toàn bộ 1-6 ảnh (không thanh trượt), từ 7 ảnh trở lên thu gọn có thanh trượt."""
    import gradio as gr

    n = len(items or [])
    cols = 1 if n == 1 else (2 if n in (2, 4) else 3)
    if n <= 6:
        return gr.update(value=items or [], columns=cols, height="auto", elem_classes=["fd-gallery-expanded"])
    return gr.update(value=items, columns=3, height=440, elem_classes=["fd-gallery-scroll"])


def clear_single_scan(state: Dict[str, Any]):
    """Xóa sạch kết quả khi người dùng gỡ ảnh đã tải lên."""
    new_state = dict(state or {})
    new_state["last_detected_dishes"] = None
    new_state["last_total_nutrition"] = None
    new_state["last_nutrition_items"] = None
    return (
        None,
        _gallery_update([]),
        "",
        None,
        "",
        pd.DataFrame(),
        "",
        None,
        None,
        None,
        "",
        new_state,
        *chat_ui_updates(new_state),
    )


def run_single_scan(
    pil_img: Optional[Image.Image],
    conf_pct: float,
    use_ensemble: bool,
    seg_backend: str,
    llm_choice: str,
    state: Dict[str, Any],
):
    if pil_img is None:
        empty_df = pd.DataFrame()
        yield (
            None,
            _gallery_update([]),
            ui.no_food_alert(),
            None,
            ui.rda_panel({}, (state or {}).get("user_rda")),
            empty_df,
            "",
            None,
            None,
            None,
            "*Vui lòng tải ảnh bữa ăn lên rồi nhấn Dự đoán.*",
            state,
            *chat_ui_updates(state),
        )
        return

    conf = float(conf_pct) / 100.0
    backend_key = "sam2" if "SAM2" in seg_backend else "mobilesam"
    vol_src, detected, annot_rgb, vol_res, yolo_s, vol_s, vol_err = _single_scan_core_impl(
        pil_img, conf, use_ensemble, backend_key
    )
    boxes = detected[0].boxes

    if boxes is None or len(boxes) == 0:
        yield (
            np.asarray(vol_src),
            _gallery_update([]),
            ui.no_food_alert(),
            None,
            ui.rda_panel({}, (state or {}).get("user_rda")),
            pd.DataFrame(),
            "",
            None,
            None,
            None,
            "*Không phát hiện món ăn nào trong ảnh. Thử chụp gần hơn hoặc giảm ngưỡng tin cậy.*",
            state,
            *chat_ui_updates(state),
        )
        return

    # Resolve scale contract (ArUco / checkerboard -> metric; else reference_serving_fallback)
    raw_scale = getattr(getattr(vol_res, "scale_result", None), "scale_source", None) if vol_res else None
    if raw_scale in _CALIBRATED_SCALE_SOURCES:
        effective_scale = raw_scale
        volume_estimations = list(getattr(vol_res, "estimations", []) or [])
        status_html = ui.volume_note_html(effective_scale, requested_backend=backend_key, backend_used="SAM2Segmenter" if backend_key == "sam2" else "MobileSAMSegmenter")
    elif vol_res is not None:
        effective_scale = "reference_serving_fallback"
        volume_estimations = []
        status_html = ui.volume_note_html("reference_serving_fallback", requested_backend=backend_key)
    else:
        effective_scale = None
        volume_estimations = []
        status_html = ui.volume_note_html(None, error=vol_err, requested_backend=backend_key)

    time_html = ui.time_note_html(
        yolo_s=yolo_s,
        pipeline_s=vol_s,
        backend_label="SAM2" if backend_key == "sam2" else "MobileSAM" if vol_s is not None else None,
    )

    vol_rgb = np.asarray(vol_src)
    orig_img = detected[0].orig_img
    raw_entries = []
    for box in boxes:
        cid = int(box.cls[0].item())
        if cid < 0 or cid >= len(class_names):
            continue
        cname = class_names[cid]["name"]
        c_conf = int(round(float(box.conf[0].item()) * 100))
        b_arr = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], "cpu") else np.asarray(box.xyxy[0])

        if cname == "Con nguoi (Human)":
            continue

        est = _find_est(volume_estimations, b_arr)
        if est is not None and est.nutrition:
            nutr = dict(est.nutrition)
            nutr_std = dict(est.nutrition_std)
            serving = f"khẩu phần ước lượng {est.mass_g:.0f} ± {est.mass_std_g:.0f} g"
            crop_b64 = _render_seg_crop_b64(vol_rgb, est.mask, est.bbox) or _crop_to_b64(orig_img, b_arr)
            thumb_html = ui.thumb_img(crop_b64) if crop_b64 else ""
            raw_entries.append({
                "class_name": cname, "conf": c_conf, "serving": serving,
                "nutrition": nutr, "nutrition_std": nutr_std, "has_volume": True,
                "volume_cm3": float(est.volume_cm3), "mass_g": float(est.mass_g),
                "mass_std_g": float(est.mass_std_g), "confidence_level": est.confidence_level,
                "estimation_method": est.estimation_method, "warnings": list(est.warnings or []),
                "thumb_html": thumb_html, "bbox": [int(round(float(v))) for v in b_arr[:4]],
            })
        else:
            nutr = dict(class_names[cid].get("nutrition") or {})
            serving = class_names[cid].get("serving_type", "1 khẩu phần")
            crop_b64 = _crop_to_b64(orig_img, b_arr)
            thumb_html = ui.thumb_img(crop_b64) if crop_b64 else ""
            raw_entries.append({
                "class_name": cname, "conf": c_conf, "serving": serving,
                "nutrition": nutr, "nutrition_std": None, "has_volume": False,
                "volume_cm3": None, "mass_g": None, "mass_std_g": None,
                "confidence_level": None, "estimation_method": "", "warnings": [],
                "thumb_html": thumb_html, "bbox": [int(round(float(v))) for v in b_arr[:4]],
            })

    active_entries = _absorb_contained_ingredients(raw_entries, containment_thr=0.70)
    total_nutrition = _new_total_nutrition()
    total_std = {k: 0.0 for k in total_nutrition}
    for e in active_entries:
        for k in total_nutrition:
            if k in e["nutrition"] and e["nutrition"][k] is not None:
                total_nutrition[k] += float(e["nutrition"][k])
                if e["nutrition_std"] and e["nutrition_std"].get(k):
                    total_std[k] = (total_std[k] ** 2 + float(e["nutrition_std"][k]) ** 2) ** 0.5

    grouped = _group_yolo_entries_by_class(active_entries)
    dish_cards_html = []
    nutrition_data = []
    for g in grouped:
        gn = g["nutrition"]
        gs = ui.vi_serving(g["serving"])
        chips = "".join(_nutri_chip(n, gn.get(n), *get_nutri_score_color(n, gn.get(n), gs)) for n in ["Calories", "Protein", "Fat", "Saturates", "Sugar", "Salt"])
        note = ui.portion_badge_html(g["volume_cm3"], g["mass_g"], g["mass_std_g"], g["confidence_level"]) if g["has_volume"] else ""
        if g.get("contained_ingredients"):
            ing = ", ".join(f"{ci['class_name'].split('(')[0].strip()} ({ci['conf']}%)" for ci in g["contained_ingredients"])
            note += (f"<br>" if note else "") + f"<span class='portion-data-note'>🧩 Đã gộp: {ing}</span>"
        thumbs = g["thumbs"][0] if g["thumbs"] else ""
        dish_cards_html.append(ui.dish_card(g["display_name"], g["conf"], gs, thumbs, chips, note))
        nutrition_data.append({
            "Món ăn": g["display_name"],
            "Tin cậy (%)": g["conf"],
            "Khẩu phần": gs,
            "Khối lượng (g)": f"{g['mass_g']:.0f} ± {g['mass_std_g']:.0f} g" if g["has_volume"] else "Cần ArUco",
            "Thể tích (cm³)": f"{g['volume_cm3']:.0f} cm³" if g["has_volume"] else "Cần ArUco",
            "Calo (kcal)": round(float(gn.get("Calories", 0) or 0), 1),
            "Protein (g)": round(float(gn.get("Protein", 0) or 0), 1),
            "Carb (g)": round(float(gn.get("Carbs", 0) or 0), 1),
            "Chất béo (g)": round(float(gn.get("Fat", 0) or 0), 1),
            "Muối (g)": round(float(gn.get("Salt", 0) or 0), 2),
        })

    kpi_block = status_html + time_html + _totals_kpi_row(total_nutrition, total_std) + ui.medical_disclaimer_html("Kết quả ước lượng")
    donut_fig = ui.donut_macro_fig(total_nutrition["Protein"], total_nutrition["Fat"], total_nutrition["Carbs"], total_nutrition["Calories"])
    rda_html = ui.rda_panel(total_nutrition, (state or {}).get("user_rda"))
    df_out = pd.DataFrame(nutrition_data)
    cards_out = f'<div class="result-panel">{"".join(dish_cards_html)}</div>' if dish_cards_html else ""

    # Gallery ảnh phân tích 3D (mask overlay, depth, scale)
    vis_gallery = []
    if vol_res is not None:
        if getattr(vol_res, "mask_overlay", None) is not None:
            vis_gallery.append((vol_res.mask_overlay, f"Phân đoạn ({'SAM2' if backend_key == 'sam2' else 'MobileSAM'})"))
        if getattr(vol_res, "depth_colored", None) is not None:
            vis_gallery.append((cv2.cvtColor(vol_res.depth_colored, cv2.COLOR_BGR2RGB), "Bản đồ độ sâu (Depth Anything V2)"))
        if getattr(vol_res, "scale_overlay", None) is not None:
            vis_gallery.append((cv2.cvtColor(vol_res.scale_overlay, cv2.COLOR_BGR2RGB), "Thước đo tỷ lệ (mm/px)"))

    # Exports: JPG / CSV / JSON
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    jpg_path = os.path.join(tempfile.gettempdir(), f"food_scan_{ts}.jpg")
    Image.fromarray(annot_rgb).save(jpg_path, format="JPEG", quality=92)
    csv_path = os.path.join(tempfile.gettempdir(), f"food_scan_{ts}.csv")
    df_out.to_csv(csv_path, index=False, encoding="utf-8-sig")
    json_path = os.path.join(tempfile.gettempdir(), f"food_scan_{ts}.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump({
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "scale_source": effective_scale,
            "total_nutrition": {k: round(v, 2) for k, v in total_nutrition.items()},
            "items": nutrition_data,
        }, jf, ensure_ascii=False, indent=2)

    # Update state for Chat Tab
    new_state = dict(state or {})
    count_dict = {}
    for e in active_entries:
        count_dict[e["class_name"]] = count_dict.get(e["class_name"], 0) + 1
    new_state["last_detected_dishes"] = count_dict
    new_state["last_total_nutrition"] = {k: round(v, 2) for k, v in total_nutrition.items()}
    new_state["last_nutrition_items"] = [
        {"name": e["class_name"], "mass": e.get("mass_g"), "nutrition": e.get("nutrition")}
        for e in active_entries
    ]

    base_payload = (
        annot_rgb,
        _gallery_update(vis_gallery),
        kpi_block,
        donut_fig,
        rda_html,
        df_out,
        cards_out,
        jpg_path,
        csv_path,
        json_path,
    )
    chat_updates = chat_ui_updates(new_state)
    yield (*base_payload, _scan_chat_pointer(count_dict), new_state, *chat_updates)


def _multiview_core_impl(images_with_names: List[Tuple[str, Image.Image]], conf: float, use_ensemble: bool, backend_key: str):
    records = []
    for idx, (fname, pil_img) in enumerate(images_with_names):
        vol_src, detected, annot_rgb, vol_res, yolo_s, vol_s, _ = _single_scan_core_impl(
            pil_img, conf, use_ensemble, backend_key
        )
        # Giảm kích thước ảnh trả về qua ZeroGPU IPC để tăng tốc phản hồi
        ah, aw = annot_rgb.shape[:2]
        if max(ah, aw) > 960:
            s = 960.0 / max(ah, aw)
            annot_rgb = cv2.resize(annot_rgb, (int(aw * s), int(ah * s)), interpolation=cv2.INTER_AREA)

        boxes = detected[0].boxes
        raw_src = getattr(getattr(vol_res, "scale_result", None), "scale_source", None) if vol_res else None
        ests = list(getattr(vol_res, "estimations", []) or []) if raw_src in _CALIBRATED_SCALE_SOURCES else []
        eff_scale = raw_src if raw_src in _CALIBRATED_SCALE_SOURCES else "reference_serving_fallback"

        raw_entries = []
        if boxes is not None:
            for b in boxes:
                cid = int(b.cls[0].item())
                if cid < 0 or cid >= len(class_names):
                    continue
                cname = class_names[cid]["name"]
                if cname == "Con nguoi (Human)":
                    continue
                c_conf = int(round(float(b.conf[0].item()) * 100))
                b_arr = b.xyxy[0].cpu().numpy() if hasattr(b.xyxy[0], "cpu") else np.asarray(b.xyxy[0])
                est = _find_est(ests, b_arr)
                if est is not None and est.nutrition:
                    mg = float(est.mass_g)
                    vc = float(est.volume_cm3)
                    nutr = dict(est.nutrition)
                    has_v = True
                else:
                    mg = float(class_names[cid].get("serving_size_g", 0.0) or 0.0)
                    vc = None
                    nutr = dict(class_names[cid].get("nutrition") or {})
                    has_v = False
                raw_entries.append({
                    "class_name": cname, "conf": c_conf, "bbox": [float(v) for v in b_arr[:4]],
                    "has_volume": has_v, "mass_g": mg, "volume_cm3": vc, "nutrition": nutr,
                })

        active = _absorb_contained_ingredients(raw_entries)
        per_mass, per_vol, per_conf = {}, {}, {}
        v_nutr = _new_total_nutrition()
        tot_m = 0.0
        for e in active:
            cn = e["class_name"]
            per_mass[cn] = per_mass.get(cn, 0.0) + float(e["mass_g"] or 0.0)
            if e["has_volume"] and e["volume_cm3"] is not None:
                per_vol[cn] = per_vol.get(cn, 0.0) + float(e["volume_cm3"])
            per_conf[cn] = max(per_conf.get(cn, 0), int(e["conf"]))
            tot_m += float(e["mass_g"] or 0.0)
            for k in v_nutr:
                if e["nutrition"].get(k) is not None:
                    v_nutr[k] += float(e["nutrition"][k])
        records.append({
            "view_idx": idx + 1, "file_name": fname, "annotated_rgb": annot_rgb,
            "scale_source": eff_scale, "total_mass_g": round(tot_m, 1),
            "total_calories": round(v_nutr["Calories"], 1),
            "per_class_mass": per_mass, "per_class_vol": per_vol,
            "per_class_conf": per_conf, "n_dishes": len(active),
            "time_s": round((yolo_s or 0) + (vol_s or 0), 2),
        })
    return records


def run_multiview_scan(
    file_objs,
    conf_pct: float,
    use_ensemble: bool,
    seg_backend: str,
    llm_choice: str,
    state: Dict[str, Any],
):
    if not file_objs or len(file_objs) < 2:
        yield (
            _gallery_update([]),
            "<div class='volume-status-note'>📐 Vui lòng chọn từ <b>2–12 ảnh</b> chụp cùng một bữa ăn có đặt marker ArUco 30 mm (khuyến nghị 2–6 ảnh).</div>",
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            "*Cần tối thiểu 2 ảnh góc chụp khác nhau.*",
            state,
            *chat_ui_updates(state),
        )
        return

    files_slice = list(file_objs)[:12]
    imgs_named = []
    for i, fobj in enumerate(files_slice):
        fpath = (
            fobj if isinstance(fobj, str)
            else (getattr(fobj, "path", None) or getattr(fobj, "name", None) or (fobj.get("path") if isinstance(fobj, dict) else None))
        )
        if not fpath or not os.path.exists(fpath):
            continue
        img = ImageOps.exif_transpose(Image.open(fpath).convert("RGB"))
        img.thumbnail((1024, 1024))
        imgs_named.append((Path(fpath).name, img))

    if len(imgs_named) < 2:
        yield (
            _gallery_update([]),
            "<div class='volume-status-note'>⚠️ Không đọc đủ từ 2 tệp ảnh hợp lệ để tổng hợp đa góc.</div>",
            pd.DataFrame(),
            pd.DataFrame(),
            None,
            "*Vui lòng chọn lại tối thiểu 2 tệp ảnh PNG/JPG hợp lệ.*",
            state,
            *chat_ui_updates(state),
        )
        return

    backend_key = "sam2" if "SAM2" in seg_backend else "mobilesam"
    conf_val = float(conf_pct) / 100.0
    t0 = time.time()
    records = _multiview_core_impl(imgs_named, conf_val, use_ensemble, backend_key)
    elapsed = round(time.time() - t0, 2)

    n_views = len(records)
    view_masses = [r["total_mass_g"] for r in records]
    med_mass = float(np.median(view_masses))
    spread = float(np.max(view_masses) - np.min(view_masses)) if len(view_masses) > 1 else 0.0
    cv_pct = (float(np.std(view_masses)) / float(np.mean(view_masses)) * 100.0) if np.mean(view_masses) > 0 else 0.0

    class_lookup = {c["name"]: c for c in class_names}
    appearances = {}
    for vr in records:
        for cn, mg in vr["per_class_mass"].items():
            appearances.setdefault(cn, []).append((mg, vr["per_class_vol"].get(cn), vr["per_class_conf"].get(cn, 0)))

    min_votes = max(1, (n_views + 1) // 2)
    consensus = [cn for cn, vals in appearances.items() if len(vals) >= min_votes]
    outliers = [cn for cn, vals in appearances.items() if len(vals) < min_votes]
    if not consensus and appearances:
        consensus, outliers = list(appearances.keys()), []

    tot_nutr = _new_total_nutrition()
    cons_items = []
    for cn in consensus:
        vals = appearances[cn]
        med_m = round(float(np.median([v[0] for v in vals])), 1)
        vols = [v[1] for v in vals if v[1] is not None]
        med_v = round(float(np.median(vols)), 1) if vols else None
        avg_c = int(round(float(np.mean([v[2] for v in vals]))))
        c_info = class_lookup.get(cn, {})
        n_100 = c_info.get("nutrition_per_100g") or {}
        if n_100 and med_m > 0:
            item_n = {k: round(float(v) * (med_m / 100.0), 2) for k, v in n_100.items()}
        else:
            item_n = dict(c_info.get("nutrition") or {})
        for k in tot_nutr:
            tot_nutr[k] += float(item_n.get(k, 0.0) or 0.0)
        cons_items.append({
            "Món ăn": cn, "Xuất hiện": f"{len(vals)}/{n_views} góc", "Tin cậy TB (%)": avg_c,
            "Khối lượng trung vị (g)": med_m, "Thể tích (cm³)": med_v if med_v is not None else "Cần ArUco",
            "Calo (kcal)": round(float(item_n.get("Calories", 0)), 1),
            "Protein (g)": round(float(item_n.get("Protein", 0)), 1),
            "Carb (g)": round(float(item_n.get("Carbs", 0)), 1),
            "Chất béo (g)": round(float(item_n.get("Fat", 0)), 1),
            "_raw_nutrition": item_n,
        })

    kpi_html = (
        f"<div class='volume-status-note'>✅ Hoàn tất <b>Multi-View Median ({n_views} góc)</b> · "
        f"Thời gian: <b>{elapsed:.1f}s</b>"
        + (f" · Đã lọc nhiễu đơn góc: {', '.join(outliers)}" if outliers else "")
        + "</div>"
        + ui.kpi_row([
            ui.kpi_card("Tổng khối lượng (Trung vị)", f"{med_mass:.1f}", unit="g", sub=f"Dao động {spread:.0f} g · CV {cv_pct:.1f}%", icon="⚖️", accent="amber"),
            ui.kpi_card("Tổng năng lượng", f"{tot_nutr['Calories']:.1f}", unit="kcal", sub=f"Từ {len(cons_items)} món đồng thuận", icon="🔥", accent="red"),
            ui.kpi_card("Số góc hợp nhất", f"{n_views}", unit="góc", sub=f"Lọc {len(outliers)} nhiễu", icon="📐", accent="teal"),
        ])
        + _totals_kpi_row(tot_nutr)
    )

    gallery = [(r["annotated_rgb"], f"Góc {r['view_idx']}: {r['total_mass_g']}g · {r['total_calories']} kcal ({r['scale_source']})") for r in records]
    df_cons = pd.DataFrame([{k: v for k, v in it.items() if k != "_raw_nutrition"} for it in cons_items])
    df_views = pd.DataFrame([{
        "Góc chụp": f"Góc {r['view_idx']} ({r['file_name']})", "Nguồn tỷ lệ": r["scale_source"],
        "Số món": r["n_dishes"], "Tổng khối lượng (g)": r["total_mass_g"],
        "Tổng Calo (kcal)": r["total_calories"], "Thời gian (s)": r["time_s"],
    } for r in records])

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = os.path.join(tempfile.gettempdir(), f"multiview_{ts}.json")
    with open(json_path, "w", encoding="utf-8") as jf:
        json.dump({
            "mode": "multi_view_median", "n_views": n_views,
            "median_meal_mass_g": round(med_mass, 1), "total_nutrition": tot_nutr,
            "items": [{k: v for k, v in it.items() if k != "_raw_nutrition"} for it in cons_items],
        }, jf, ensure_ascii=False, indent=2)

    new_state = dict(state or {})
    count_dict = {it["Món ăn"]: 1 for it in cons_items}
    new_state["last_detected_dishes"] = count_dict
    new_state["last_total_nutrition"] = {k: round(v, 2) for k, v in tot_nutr.items()}
    new_state["last_nutrition_items"] = [
        {"name": it["Món ăn"], "mass": it["Khối lượng trung vị (g)"], "nutrition": it["_raw_nutrition"]}
        for it in cons_items
    ]

    gallery_upd = _gallery_update(gallery)
    chat_updates = chat_ui_updates(new_state)
    yield gallery_upd, kpi_html, df_cons, df_views, json_path, _scan_chat_pointer(count_dict), new_state, *chat_updates


# ── LLM Dispatch (ZeroGPU Qwen3.5 -> API -> Ollama -> Rule Engine) ───
@_gpu_decorator(duration=45)
def _generate_qwen_zerogpu(messages: List[Dict[str, str]], max_new_tokens: int = 650) -> str:
    processor = _QWEN_CACHE.get("processor")
    model = _QWEN_CACHE.get("model")
    if processor is None or model is None:
        raise RuntimeError("Qwen/Qwen3.5-4B chưa sẵn sàng trên ZeroGPU.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    norm_msgs = [
        {"role": m["role"], "content": [{"type": "text", "text": str(m["content"])}]}
        for m in messages
    ]
    template_kwargs = dict(
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    try:
        inputs = processor.apply_chat_template(
            norm_msgs, enable_thinking=False, **template_kwargs
        ).to(device)
    except TypeError:
        inputs = processor.apply_chat_template(norm_msgs, **template_kwargs).to(device)

    tok = getattr(processor, "tokenizer", processor)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", None)
    gen_kwargs: Dict[str, Any] = dict(
        max_new_tokens=max_new_tokens,
        temperature=0.15,
        do_sample=True,
        top_p=0.85,
    )
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = int(pad_id)

    with torch.inference_mode():
        out = model.generate(**inputs, **gen_kwargs)
    gen_ids = out[0][inputs["input_ids"].shape[-1]:]
    raw_text = processor.decode(gen_ids, skip_special_tokens=True).strip()
    return re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()


def _call_llm(messages: List[Dict[str, str]], preferred: str = "Tự động", max_new_tokens: int = 650) -> str:
    is_auto = not preferred or preferred == "Tự động"
    backend = resolve_llm_backend(preferred)

    if (backend == "Qwen3.5-4B (ZeroGPU)" or is_auto) and _QWEN_CACHE.get("model") is not None:
        try:
            ans = _generate_qwen_zerogpu(messages, max_new_tokens=max_new_tokens)
            if ans:
                return ans
        except Exception as e:
            print(f"[Qwen ZeroGPU] fallback do lỗi: {e}")

    if backend == "Ollama (Local)" or is_auto:
        try:
            tags = requests.get("http://localhost:11434/api/tags", timeout=1.2).json()
            models = [m["name"] for m in tags.get("models", [])]
            if models:
                chosen = next((p for p in ("dinhduong-ai:latest", "dinhduong-ai", "Qwen3.5-4B:latest", "llama3.2:latest") if p in models), models[0])
                res = requests.post(
                    "http://localhost:11434/api/chat",
                    json={"model": chosen, "messages": messages, "stream": False, "options": {"temperature": 0.15, "num_predict": max(max_new_tokens, 900)}},
                    timeout=60,
                )
                if res.status_code == 200:
                    raw = res.json().get("message", {}).get("content", "").strip()
                    return re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
        except Exception as e:
            if not is_auto:
                print(f"[Ollama] lỗi: {e}")

    if (backend == "Hugging Face API" or is_auto) and get_secret("HF_TOKEN"):
        try:
            res = requests.post(
                "https://router.huggingface.co/v1/chat/completions",
                headers={"Authorization": f"Bearer {get_secret('HF_TOKEN')}", "Content-Type": "application/json"},
                json={"model": os.environ.get("HF_LLM_MODEL", "Qwen/Qwen2.5-72B-Instruct"), "messages": messages, "temperature": 0.15, "max_tokens": max(max_new_tokens, 900)},
                timeout=60,
            )
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[HF API] lỗi: {e}")

    if (backend == "Gemini" or is_auto) and get_secret("GEMINI_API_KEY"):
        try:
            import google.generativeai as genai  # type: ignore
            genai.configure(api_key=get_secret("GEMINI_API_KEY"))
            sys_txt = "\n".join(m["content"] for m in messages if m["role"] == "system")
            user_txt = "\n\n".join(f"{m['role']}: {m['content']}" for m in messages if m["role"] != "system")
            m = genai.GenerativeModel("gemini-2.5-flash", system_instruction=sys_txt)
            return m.generate_content(user_txt).text.strip()
        except Exception as e:
            print(f"[Gemini] lỗi: {e}")

    if (backend == "OpenRouter" or is_auto) and get_secret("OPENROUTER_API_KEY"):
        try:
            res = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": f"Bearer {get_secret('OPENROUTER_API_KEY')}", "Content-Type": "application/json"},
                json={"model": "google/gemini-2.5-flash:free", "messages": messages, "temperature": 0.15},
                timeout=60,
            )
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[OpenRouter] lỗi: {e}")

    if (backend == "Cerebras" or is_auto) and get_secret("CEREBRAS_API_KEY"):
        try:
            res = requests.post(
                "https://api.cerebras.ai/v1/chat/completions",
                headers={"Authorization": f"Bearer {get_secret('CEREBRAS_API_KEY')}", "Content-Type": "application/json"},
                json={"model": "gpt-oss-120b", "messages": messages, "temperature": 0.15},
                timeout=60,
            )
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[Cerebras] lỗi: {e}")

    if (backend == "Cloudflare" or is_auto) and get_secret("CLOUDFLARE_ACCOUNT_ID") and get_secret("CLOUDFLARE_API_TOKEN"):
        try:
            cid, tok = get_secret("CLOUDFLARE_ACCOUNT_ID"), get_secret("CLOUDFLARE_API_TOKEN")
            res = requests.post(
                f"https://api.cloudflare.com/client/v4/accounts/{cid}/ai/v1/chat/completions",
                headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"},
                json={"model": "@cf/meta/llama-3.1-8b-instruct", "messages": messages},
                timeout=60,
            )
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            print(f"[Cloudflare] lỗi: {e}")

    return ""


def _rule_engine_meal_summary(count_dict: Dict[str, int], total_nutrition: Dict[str, float], state: Dict[str, Any]) -> str:
    facts = build_structured_facts(total_nutrition, (state or {}).get("user_profile"), (state or {}).get("user_rda"), count_dict)
    rem = facts.get("remaining_daily_budget") or {}
    rem_k = float(rem.get("remaining_kcal", 0) or 0)
    rem_p = float(rem.get("remaining_protein_g", 0) or 0)
    goal_k = ((state or {}).get("user_profile") or {}).get("goal", "maintain")
    excl = set(count_dict.keys()) if isinstance(count_dict, dict) else set()
    sug_md = format_remaining_meals_md(rem_k, rem_p, goal=goal_k, exclude_dishes=excl, single_limit=2)
    return (
        f"### 🥗 Tóm Tắt Dinh Dưỡng (Rule Engine)\n"
        f"- **Bữa vừa quét:** `{total_nutrition.get('Calories', 0):.0f} kcal` | "
        f"`Protein {total_nutrition.get('Protein', 0):.1f}g` | "
        f"`Carb {total_nutrition.get('Carbs', 0):.1f}g` | `Béo {total_nutrition.get('Fat', 0):.1f}g`\n"
        + (f"- **Còn lại trong ngày:** `{rem_k:.0f} kcal` · thiếu `{rem_p:.1f}g` Protein\n" if rem else "")
        + (f"\n{sug_md}\n" if sug_md else "")
        + "\n💡 *Sang tab **💬 Tư vấn dinh dưỡng** để trò chuyện sâu hơn với **Qwen3.5-4B** về bữa ăn vừa quét.*"
    )


def summarize_meal_advice(count_dict: Dict[str, int], total_nutrition: Dict[str, float], state: Dict[str, Any], llm_choice: str = "Tự động") -> str:
    facts = build_structured_facts(total_nutrition, state.get("user_profile"), state.get("user_rda"), count_dict)
    prompt = json.dumps(facts, indent=2, ensure_ascii=False)
    reply = _call_llm(
        [{"role": "system", "content": get_llm_advisory_contract()}, {"role": "user", "content": prompt}],
        preferred=llm_choice,
        max_new_tokens=160,
    )
    if reply:
        return f"### 🥗 Đánh Giá Dinh Dưỡng Bữa Ăn\n\n{reply}"
    return _rule_engine_meal_summary(count_dict, total_nutrition, state)


def chat_reply(user_msg: str, history: List[Dict[str, str]], llm_choice: str, state: Dict[str, Any]):
    text = (user_msg or "").strip()
    if not text:
        return history, ""

    new_hist = list(history or [])
    new_hist.append({"role": "user", "content": text})

    last_dishes = state.get("last_detected_dishes")
    last_nutri = state.get("last_total_nutrition")
    last_items = state.get("last_nutrition_items") or []
    user_profile = state.get("user_profile") or {}
    user_rda = state.get("user_rda") or {}

    meal_context = ""
    rem_kcal = 0.0
    rem_protein = 0.0
    tgt_kcal = int(round(float(user_rda.get("Calories", 2000.0) or 2000.0)))
    tgt_protein = round(float(user_rda.get("Protein", 60.0) or 60.0), 1)
    goal_key = user_profile.get("goal", "maintain")
    exclude_set = set(last_dishes.keys()) if isinstance(last_dishes, dict) else set()

    if last_nutri:
        tot_kcal = int(round(float(last_nutri.get("Calories", 0.0) or 0.0)))
        tot_p = round(float(last_nutri.get("Protein", 0.0) or 0.0), 1)
        tot_f = round(float(last_nutri.get("Fat", 0.0) or 0.0), 1)
        tot_c = round(float(last_nutri.get("Carbs", 0.0) or 0.0), 1)
        target_fat = int(round(float(user_rda.get("Fat", 55.0) or 55.0)))
        goal_str = GOAL_VI.get(goal_key, str(goal_key))
        raw_rem = tgt_kcal - tot_kcal
        rem_kcal = float(max(0, raw_rem))
        rem_protein = max(0.0, round(tgt_protein - tot_p, 1))
        pct_kcal = round((tot_kcal / max(tgt_kcal, 1)) * 100)

        meal_plan = plan_remaining_meals(rem_kcal, rem_protein, goal_key, exclude_dishes=exclude_set, limit=3)
        cands = meal_plan["single_options"]
        cand_lines = "\n".join(
            f"- Lựa chọn {idx + 1} (hoặc): {_dish_prompt_label(m)}: {m['calories_kcal']} kcal, Protein {m['protein_g']}g, Fat {m['fat_g']}g, Carb {m['carbs_g']}g"
            for idx, m in enumerate(cands)
        )
        pair_txt = ""
        m_plan = meal_plan.get("multi_meal_plan") or meal_plan.get("two_meal_plan") or []
        if m_plan:
            mp_k = meal_plan.get("multi_total_kcal", meal_plan.get("pair_total_kcal", 0.0))
            mp_p = meal_plan.get("multi_total_protein", meal_plan.get("pair_total_protein", 0.0))
            slot_lbls = ["Bữa chính 1 (Trưa)", "Bữa chính 2 (Tối)", "Bữa còn lại (Sáng/Phụ)"] if len(m_plan) >= 3 else ["Bữa tiếp theo", "Bữa còn lại"]
            m_lines = "\n".join(
                f"- {slot_lbls[idx]}: {_dish_prompt_label(m)}: {m['calories_kcal']} kcal, {m['protein_g']}g Protein"
                for idx, m in enumerate(m_plan[:len(slot_lbls)])
            )
            pair_txt = (
                f"\n[PHƯƠNG ÁN {len(m_plan)} BỮA CÂN ĐỐI ({mp_k:.0f} kcal, {mp_p:.1f}g Protein vs thiếu {rem_protein:.1f}g)]:\n"
                f"{m_lines}"
            )
        items_desc = "\n".join(
            f"- {it.get('name')}: {round(float(it.get('mass') or 0), 1)}g ({round(float((it.get('nutrition') or {}).get('Calories', 0)), 1)} kcal)"
            for it in last_items
        )
        diff_note = (
            f"{tgt_kcal} - {tot_kcal} = CÒN LẠI {rem_kcal:.0f} kcal (chiếm {pct_kcal}% mục tiêu ngày; còn thiếu {tgt_protein:.1f} - {tot_p:.1f} = {rem_protein:.1f}g Protein)"
            if raw_rem >= 0
            else f"{tgt_kcal} - {tot_kcal} = ĐÃ VƯỢT {abs(raw_rem):.0f} kcal (chiếm {pct_kcal}% mục tiêu ngày; nên ăn nhẹ tối đa chất xơ/rau)"
        )
        meal_context = (
            f"\n\n[DỮ LIỆU BỮA ĂN VỪA QUÉT]:\n{items_desc}\n"
            f"Tổng: {tot_kcal} kcal ({pct_kcal}% mục tiêu {tgt_kcal} kcal/ngày; Protein {tot_p:.1f}g, Fat {tot_f:.1f}g, Carb {tot_c:.1f}g).\n"
            f"[PHÉP TRỪ MỤC TIÊU NGÀY ({goal_str}, mục tiêu đạm {tgt_protein:.1f}g, chất béo giới hạn {target_fat}g)]:\n"
            f"{diff_note}.\n"
            f"[LỰA CHỌN ĐƠN LẺ TỪ CSDL NIN]:\n{cand_lines}{pair_txt}\n"
            f"QUY TẮC TRÌNH BÀY (viết đủ 3 mục với đúng 3 tiêu đề dưới đây, giữ tiêu đề sạch đẹp không thêm ghi chú ngoặc đơn, không dùng dấu backtick):\n"
            f"- Tiêu đề '### 1. Nhận xét bữa vừa quét': viết đúng 2 câu ngắn nêu {tot_kcal} kcal (chiếm {pct_kcal}% mục tiêu ngày) và cân bằng chất dinh dưỡng.\n"
            f"- Tiêu đề '### 2. Phép trừ calo & protein còn lại': 2 gạch đầu dòng ghi đúng {tgt_kcal} - {tot_kcal} = {rem_kcal:.0f} kcal còn lại và thiếu {rem_protein:.1f}g Protein ({tgt_protein:.1f} - {tot_p:.1f}).\n"
            f"- Tiêu đề '### 3. Gợi ý các món ăn tiếp theo trong ngày': BẮT BUỘC ghi rõ định lượng từng thành phần (ví dụ: 150g cơm (1 chén) + 150g thịt/ức gà + 100g rau xanh) từ [PHƯƠNG ÁN {len(m_plan) or 2} BỮA CÂN ĐỐI] và/hoặc [LỰA CHỌN ĐƠN LẺ]; nếu nêu lựa chọn đơn lẻ PHẢI viết chữ 'Hoặc' giữa từng lựa chọn để biết chỉ chọn 1; tổng Protein KHÔNG vượt quá {rem_protein + 8:.0f}g."
        )
    elif user_rda:
        day_plan = plan_full_day_menu(tgt_kcal, tgt_protein, goal=goal_key)
        day_lines = "\n".join(
            f"- {slot}: {_dish_prompt_label(m)}: {m['calories_kcal']} kcal, Protein {m['protein_g']}g"
            for slot, m in (day_plan.get("meals") or [])
        )
        cands = suggest_next_meals(tgt_kcal * 0.4, tgt_protein * 0.4, goal_key, limit=3)
        cand_lines = "\n".join(
            f"- Lựa chọn đơn {idx + 1}: {_dish_prompt_label(m)}: {m['calories_kcal']} kcal, Protein {m['protein_g']}g"
            for idx, m in enumerate(cands)
        )
        goal_str = GOAL_VI.get(goal_key, str(goal_key))
        meal_context = (
            f"\n\n[MỤC TIÊU NGÀY ({goal_str})]: {tgt_kcal} kcal, {tgt_protein:.0f}g Protein.\n"
            f"[THỰC ĐƠN MẪU CẢ NGÀY TỪ CSDL NIN ({day_plan.get('total_kcal', 0):.0f} kcal, {day_plan.get('total_protein', 0):.1f}g Protein)]:\n{day_lines}\n"
            f"[MỘT SỐ MÓN ĐƠN LẺ THAM KHẢO]:\n{cand_lines}\n"
            f"QUY TẮC: Nếu người dùng hỏi thực đơn cả ngày/theo mục tiêu, BẮT BUỘC liệt kê đủ Bữa sáng, Bữa trưa, Bữa tối (và Bữa phụ nếu có) từ [THỰC ĐƠN MẪU CẢ NGÀY], giữ nguyên định lượng chi tiết cơm/thịt/rau từng phần sao cho gần mục tiêu {tgt_kcal} kcal · {tgt_protein:.0f}g Protein."
        )

    sys_ctx = (
        "Bạn là chuyên gia tư vấn dinh dưỡng ẩm thực Việt Nam (trả lời hoàn toàn bằng tiếng Việt, khoa học, súc tích, không bịa đặt tên món).\n"
        "LƯU Ý Y TẾ: Số liệu chỉ mang tính tham khảo." + meal_context
    )

    api_msgs = [{"role": "system", "content": sys_ctx}] + [
        {"role": m["role"], "content": m["content"]} for m in new_hist
    ]
    ans = _call_llm(api_msgs, preferred=llm_choice, max_new_tokens=650)
    if ans:
        ans = ensure_complete_meal_suggestions(
            ans,
            rem_kcal if last_nutri else float(tgt_kcal),
            rem_protein if last_nutri else tgt_protein,
            goal=goal_key,
            exclude_dishes=exclude_set if last_nutri else None,
            user_prompt=text,
            full_day_mode=not bool(last_nutri),
        )
    else:
        tot_c = int(round(float((last_nutri or {}).get("Calories", 0.0) or 0.0)))
        tot_p = round(float((last_nutri or {}).get("Protein", 0.0) or 0.0), 1)
        rem_c = float(max(0, tgt_kcal - tot_c))
        rem_p = max(0.0, round(tgt_protein - tot_p, 1))
        sug_md = (
            format_remaining_meals_md(
                rem_c,
                rem_p,
                goal_key,
                exclude_dishes=exclude_set,
                single_limit=3,
            )
            if last_nutri
            else format_full_day_menu_md(tgt_kcal, tgt_protein, goal=goal_key)
        )
        calc_line = (
            f"**Phép trừ mục tiêu ngày:** {tgt_kcal} − {tot_c} = **{rem_c:.0f} kcal** còn lại · thiếu **{rem_p:.1f}g Protein**\n"
            if last_nutri
            else f"**Mục tiêu ngày ({GOAL_VI.get(goal_key, goal_key)}):** {tgt_kcal} kcal · {tgt_protein:.0f}g Protein\n"
        )
        ans = (
            "*(Hiện ZeroGPU Qwen3.5 tạm bận hoặc chưa cấu hình API Key — hiển thị tính toán trực tiếp từ Rule Engine)*\n\n"
            + (f"**Bữa vừa quét:** {tot_c} kcal · {tot_p:.1f}g Protein\n" if last_nutri else "")
            + calc_line
            + f"\n{sug_md}"
        )

    new_hist.append({"role": "assistant", "content": ans})
    return new_hist, ""


def about_class_table_df() -> pd.DataFrame:
    return pd.DataFrame([
        {"STT": i, "Tên món (VietFood67)": c["name"], "Khẩu phần tham chiếu": ui.vi_serving(c.get("serving_type", "")), "Calo (kcal)": (c.get("nutrition") or {}).get("Calories", "—")}
        for i, c in enumerate(class_names)
    ])
