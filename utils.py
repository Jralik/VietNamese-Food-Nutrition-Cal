import av
from ultralytics import YOLO
from ultralytics.engine.results import Results
import streamlit as st
import cv2
from PIL import Image, ImageOps
import tempfile
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer, VideoTransformerBase

import numpy as np
from io import BytesIO
import queue

import time
from collections import deque

import csv
import json
import re
import requests
import datetime
import os
import io
import base64
import pandas as pd
import plotly.graph_objects as go

import ui_components as ui

from class_names import class_names

def get_secret(key: str) -> str:
    """Đọc khóa cấu hình từ .streamlit/secrets.toml hoặc biến môi trường."""
    try:
        val = st.secrets.get(key, "")
        if val:
            return str(val).strip()
    except Exception:
        pass
    return os.environ.get(key, "").strip()


def resolve_llm_backend() -> str:
    """Tự động chọn backend tư vấn khả dụng trong nền mà không hiển thị cấu hình trên UI."""
    existing = st.session_state.get("llm_provider")
    if existing:
        return existing

    ollama_host = st.session_state.get("ollama_host", "http://localhost:11434").rstrip("/")
    preferred_models = (
        "dinhduong-ai:latest",
        "dinhduong-ai",
        "Qwen3.5-4B:latest",
        "Qwen3.5-4B",
        "llama3.2:latest",
        "tbay-ai:latest",
    )
    try:
        import requests
        resp = requests.get(f"{ollama_host}/api/tags", timeout=1.5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", []) if "name" in m]
            if models:
                chosen = next((p for p in preferred_models if p in models), models[0])
                st.session_state.llm_provider = "Ollama (Local)"
                st.session_state.ollama_host = ollama_host
                st.session_state.ollama_model = chosen
                return "Ollama (Local)"
    except Exception:
        pass

    if get_secret("GEMINI_API_KEY"):
        st.session_state.llm_provider = "Gemini"
        return "Gemini"
    if get_secret("CEREBRAS_API_KEY"):
        st.session_state.llm_provider = "Cerebras"
        st.session_state.setdefault("cerebras_model", "gpt-oss-120b")
        return "Cerebras"
    if get_secret("OPENROUTER_API_KEY"):
        st.session_state.llm_provider = "OpenRouter"
        st.session_state.setdefault("openrouter_model", "google/gemini-2.5-flash:free")
        return "OpenRouter"
    if get_secret("CLOUDFLARE_ACCOUNT_ID") and get_secret("CLOUDFLARE_API_TOKEN"):
        st.session_state.llm_provider = "Cloudflare"
        st.session_state.setdefault("cloudflare_model", "@cf/meta/llama-3.1-8b-instruct")
        return "Cloudflare"

    st.session_state.llm_provider = "Ollama (Local)"
    st.session_state.ollama_host = ollama_host
    st.session_state.setdefault("ollama_model", "dinhduong-ai:latest")
    return "Ollama (Local)"


# RAG: lazy import — only loaded when chatbot is active
# Import FoodKnowledgeBase via get_knowledge_base() to avoid heavy startup cost
def _get_rag_kb():
    """Safely import and return the RAG knowledge base. Returns None if unavailable."""
    try:
        from rag.knowledge_base import get_knowledge_base
        return get_knowledge_base()
    except Exception as e:
        print(f"[RAG] Knowledge base unavailable: {e}")
        return None

# Thứ tự chất dinh dưỡng hiển thị trên chip/card
_NUTRIENT_ORDER = ["Calories", "Protein", "Carbs", "Fat", "Saturates", "Sugar", "Salt"]


def create_fig(image, detected=False):

    if not isinstance(image, Image.Image):
        image = Image.fromarray(image)

    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    image_data_uri = base64.b64encode(buffer.getvalue()).decode()

    fig = go.Figure()
    fig.add_layout_image(
        dict(
            source=f"data:image/png;base64,{image_data_uri}",
            x=0,
            y=image.size[1],
            xref="x",
            yref="y",
            sizex=image.size[0],
            sizey=image.size[1],
            layer="below"
        )
    )

    fig.update_layout(
        xaxis_range=[0, image.size[0]],
        yaxis_range=[0, image.size[1]],
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Be Vietnam Pro, Segoe UI, sans-serif", color="#B3A795", size=12),
        margin=dict(l=0, r=0, b=18, t=0),
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        annotations=[
            dict(
                x=0.5,
                y=-0.06,
                showarrow=False,
                text="📸 Ảnh đã nhận diện" if detected else "🖼️ Ảnh gốc",
                font=dict(size=13, color="#B3A795"),
                xref="paper",
                yref="paper"
            )
        ]
    )

    return fig


def _nutri_chip(nutrient, value, color, desc):
    """Chip traffic-light cho một chất dinh dưỡng (giá trị + nhãn tiếng Việt)."""
    unit = "kcal" if nutrient == "Calories" else "g"
    value_str = "—" if value is None else f"{value:.1f} {unit}"
    return ui.traffic_chip(nutrient, value_str, desc, color)


def _dish_card_for_detection(class_id, class_name, confident, serving, bbox_image_html):
    """Card món ăn dùng chung cho video/webcam/IP/YouTube (khẩu phần tham chiếu)."""
    if class_name == "Con nguoi (Human)":
        return (f"<div class='dish-human'>🙋 Phát hiện <b>Con người</b> — "
                f"độ tin cậy <b>{confident}%</b></div>", None)

    nutrition = class_names[int(class_id)]["nutrition"]
    if not nutrition:
        return None, None

    chips = []
    for nutrient in ["Calories", "Protein", "Fat", "Saturates", "Sugar", "Salt"]:
        color, desc = get_nutri_score_color(nutrient, nutrition.get(nutrient), serving)
        chips.append(_nutri_chip(nutrient, nutrition.get(nutrient), color, desc))

    thumb = bbox_image_html or ""
    card = ui.dish_card(class_name, confident, ui.vi_serving(serving), thumb, "".join(chips))
    return card, nutrition


def _totals_kpi_row(total_nutrition, std=None):
    """Hàng KPI tổng dinh dưỡng (có ± sai số nếu có)."""
    def _std(key):
        return f"{std[key]:.1f}" if std and std.get(key) else ""
    cards = [
        ui.kpi_card("Calo", f"{total_nutrition['Calories']:.1f}", unit="kcal", std=_std("Calories"),
                    icon="🔥", accent="amber"),
        ui.kpi_card("Protein", f"{total_nutrition.get('Protein', 0):.1f}", unit="g", std=_std("Protein"),
                    icon="🍗", accent="blue"),
        ui.kpi_card("Carb", f"{total_nutrition.get('Carbs', 0):.1f}", unit="g", std=_std("Carbs"),
                    icon="🍚", accent="teal"),
        ui.kpi_card("Chất béo", f"{total_nutrition['Fat']:.1f}", unit="g", std=_std("Fat"),
                    icon="🥑", accent="purple"),
        ui.kpi_card("Bão hòa", f"{total_nutrition['Saturates']:.1f}", unit="g", std=_std("Saturates"),
                    icon="🥓", accent="red"),
        ui.kpi_card("Đường", f"{total_nutrition['Sugar']:.1f}", unit="g", std=_std("Sugar"),
                    icon="🍬", accent="green"),
        ui.kpi_card("Muối", f"{total_nutrition['Salt']:.1f}", unit="g", std=_std("Salt"),
                    icon="🧂", accent="red"),
    ]
    return ui.kpi_row(cards)


def _new_total_nutrition():
    return {
        "Calories": 0,
        "Protein": 0,
        "Carbs": 0,
        "Fat": 0,
        "Saturates": 0,
        "Sugar": 0,
        "Salt": 0,
    }

def convert_youtube_url(url):
    pattern = r"(?:https?://)?(?:www\.)?(?:youtube\.com/shorts/|youtube\.com/watch\?v=|youtu\.be/)([\w\-]{11})"
    match = re.search(pattern, url)
    
    if match:
        video_id = match.group(1)
        return f"https://youtu.be/{video_id}"
    return None


def _display_detected_frame(conf, model, youtube_url=""):
    if youtube_url:
        youtube_id = convert_youtube_url(youtube_url)
        if youtube_id:
            valid_url = youtube_id
            st.toast("Đang kết nối", icon="🕒")

            try:
                results = model(source=valid_url, stream=True, conf=conf, imgsz=640, save=True, device="cpu", vid_stride=1, half=False)
                items = {}  # class_name -> card_html
                total_nutrition = _new_total_nutrition()
                nutrition_data = []
                current_time = datetime.datetime.now()
                time_format = current_time.strftime("%d-%m-%Y")

                stop_button = st.button("⏹ Dừng")
                stop_pressed = False

                st_frame = st.empty()

                frame_count = 0
                start_time = time.time()

                totals_placeholder = st.empty()
                results_placeholder = st.empty()
                st.markdown('<div class="section-title">🍽️ Kết quả nhận diện</div>'
                            '<div class="section-sub">Các món ăn được phát hiện trong video '
                            '(cập nhật trực tiếp).</div>', unsafe_allow_html=True)

                for r in results:
                    im_bgr = r.plot()
                    frame_count += 1
                    elapsed_time = time.time() - start_time
                    if elapsed_time >= 1.0:
                        fps = frame_count / elapsed_time
                        start_time = time.time()
                        frame_count = 0
                    cv2.putText(im_bgr, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 4)

                    im_rgb = Image.fromarray(im_bgr[..., ::-1])
                    im_rgb_resized = im_rgb.resize((640, 640))
                    st_frame.image(im_rgb_resized, caption='Video dự đoán', width="stretch")
                    for pred in r.boxes:
                        class_id = int(pred.cls[0].item())
                        class_name = class_names[int(class_id)]["name"]
                        confident = int(round(pred.conf[0].item(), 2)*100)
                        serving = class_names[int(class_id)]["serving_type"]

                        if isinstance(pred.xyxy, torch.Tensor):
                            boxes = pred.xyxy.cpu().numpy()
                        else:
                            boxes = pred.xyxy.numpy()

                        image_np = r.orig_img

                        bounding_box_images = extract_bounding_box_image(image_np, boxes)

                        bbox_image_html = ""
                        if bounding_box_images:
                            bbox_image = bounding_box_images[0]
                            bbox_image_pil = Image.fromarray(cv2.cvtColor(bbox_image, cv2.COLOR_BGR2RGB))

                            buffered = io.BytesIO()
                            bbox_image_pil.save(buffered, format="JPEG")
                            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                            bbox_image_html = ui.thumb_img(img_str)

                        if class_name not in items:
                            card_html, nutrition = _dish_card_for_detection(
                                class_id, class_name, confident, serving, bbox_image_html)
                            if card_html is not None:
                                items[class_name] = card_html
                                if nutrition:
                                    for key in total_nutrition:
                                        if key in nutrition:
                                            total_nutrition[key] += nutrition[key]
                                    nutrition_data.append({
                                        "name": class_name,
                                        "serving": ui.vi_serving(serving),
                                        "conf": confident,
                                        "nutrition": {k: nutrition.get(k) for k in _NUTRIENT_ORDER},
                                    })

                    totals_placeholder.markdown(_totals_kpi_row(total_nutrition), unsafe_allow_html=True)
                    ui.render_medical_disclaimer(context="Kết quả nhận diện")
                    if items:
                        cards = "".join(items.values())
                        results_placeholder.markdown(
                            f'<div class="result-panel">{cards}</div>', unsafe_allow_html=True)

                    if stop_button:
                        stop_pressed = True
                        stop_button = None
                        break

                st.session_state.last_detected_dishes = {name: 1 for name in items}
                st.session_state.last_total_nutrition = total_nutrition

                with tempfile.NamedTemporaryFile(delete=False, suffix='.csv', dir=tempfile.gettempdir()) as csv_file:
                    csv_filename = csv_file.name
                with open(csv_filename, mode='w', newline='', encoding='utf-8-sig') as file:
                    writer = csv.writer(file)
                    writer.writerow(["Tên món", "Khẩu phần", "Tin cậy (%)", "Calo (kcal)", "Protein (g)",
                                     "Carb (g)", "Chất béo (g)", "Bão hòa (g)", "Đường (g)", "Muối (g)"])
                    for d in nutrition_data:
                        n = d["nutrition"]
                        writer.writerow([d["name"], d["serving"], d["conf"],
                                         n["Calories"], n["Protein"], n["Carbs"], n["Fat"],
                                         n["Saturates"], n["Sugar"], n["Salt"]])
                with open(csv_filename, "rb") as file:
                    the_csv = file.read()

                st.toast("Hoàn tất dự đoán. Kết quả đã sẵn sàng để tải xuống.", icon="✅")
                download_csv = st.download_button(label="📊 Kết quả dự đoán (CSV)",
                                data=the_csv,
                                file_name=f"{time_format}.csv",
                                width="stretch",
                                key=f"download_csv3_button_{time_format}")
                if download_csv:
                    os.remove(csv_filename)
            except ConnectionError as e:
                st.error(f"Không thể mở luồng video YouTube: {e}")
        else:
            st.error("Liên kết YouTube không hợp lệ hoặc không trích xuất được video ID.")
    else:
        st.error("Vui lòng nhập liên kết YouTube.")

@st.cache_resource
def load_model():
    modelpath_pt = r"./model/yolov10/YOLOv10b_VietFood67_SGD_new_bigger.pt"
    modelpath_onnx = r"./model/yolov26/best.onnx"

    if os.path.exists(modelpath_pt):
        model = YOLO(modelpath_pt)
        # Deployment workaround, not an architecture choice: keep the detector on
        # CPU. An in-process CUDA context conflicts with the volume worker's GPU
        # state (CUBLAS init failures measured); the worker owns the GPU.
        model.overrides["device"] = "cpu"
    elif os.path.exists(modelpath_onnx):
        model = YOLO(modelpath_onnx, task="detect")
    else:
        raise FileNotFoundError(
            f"Không tìm thấy model tại '{modelpath_pt}' hoặc '{modelpath_onnx}'"
        )
    return model


@st.cache_resource
def load_yolo26_onnx_model():
    """Lazily load YOLO26m ONNX detector (CPU) for zero-leakage dual-model ensemble."""
    modelpath = r"./model/yolov26/best.onnx"
    if not os.path.exists(modelpath):
        return None
    try:
        model = YOLO(modelpath, task="detect")
        return model
    except Exception as e:
        print(f"[Ensemble] Failed to load YOLO26m ONNX ({modelpath}): {e}")
        return None

def resize_image(image):
    return image.resize((640, 640))

# Define color variables
COLOR_HIGH = "#FF4A3F"    # Red for high values
COLOR_MEDIUM = "#FECB02"  # Yellow for medium values
COLOR_LOW = "#85BB2F"     # Green for low values

# Traffic-light thresholds: (low_below, medium_below) per nutrient.
# "per_100g" for per-100 g values; "portion" for any per-serving quantity
# ("1 serving", "reference serving (450 g)", volume-based "estimated portion ...").
_NUTRI_THRESHOLDS = {
    "per_100g": {
        "Calories":  (100, 200),
        "Fat":       (3, 17.5),
        "Saturates": (1.5, 5),
        "Sugar":     (5, 22.5),
        "Salt":      (0.3, 1.5),
    },
    "portion": {
        "Calories":  (150, 300),
        "Fat":       (5, 21),
        "Saturates": (2, 6),
        "Sugar":     (6, 27),
        "Salt":      (0.4, 1.8),
    },
}


def get_nutri_score_color(nutrient, value, serving_type):
    """Traffic-light color for a nutrient value. Never returns None."""
    if value is None:
        return COLOR_LOW, "—"
    thresholds = _NUTRI_THRESHOLDS["per_100g"] if serving_type == "per 100g" else _NUTRI_THRESHOLDS["portion"]
    limits = thresholds.get(nutrient)
    if limits is None:
        return COLOR_LOW, "—"
    low, medium = limits
    if value < low:
        return COLOR_LOW, "Low"
    elif value < medium:
        return COLOR_MEDIUM, "Medium"
    return COLOR_HIGH, "High"


def calculate_nutrient_percentage(nutrition):
    total_nutrition_value = (
        nutrition.get('Calories', 0) + 
        nutrition.get('Fat', 0) + 
        nutrition.get('Saturates', 0) + 
        nutrition.get('Sugar', 0) + 
        nutrition.get('Salt', 0) +
        nutrition.get('Protein', 0)
    )
    if total_nutrition_value == 0:
        return {key: 0 for key in nutrition}

    percentage = {
        "Calories": (nutrition.get('Calories', 0) / total_nutrition_value) * 100,
        "Fat": (nutrition.get('Fat', 0) / total_nutrition_value) * 100,
        "Saturates": (nutrition.get('Saturates', 0) / total_nutrition_value) * 100,
        "Sugar": (nutrition.get('Sugar', 0) / total_nutrition_value) * 100,
        "Salt": (nutrition.get('Salt', 0) / total_nutrition_value) * 100,
        "Protein": (nutrition.get('Protein', 0) / total_nutrition_value) * 100,
    }
    return percentage

import torch

def extract_bounding_box_image(image, boxes):
    h, w = image.shape[:2]
    extracted_images = []

    for box in boxes:
        if isinstance(box, torch.Tensor):
            box = box.cpu().numpy()
        x1, y1, x2, y2 = box
        startX, startY, endX, endY = int(x1), int(y1), int(x2), int(y2)
 
        startX, startY = max(0, startX), max(0, startY)
        endX, endY = min(w, endX), min(h, endY)

        bbox_image = image[startY:endY, startX:endX]
        if bbox_image.size > 0:
            extracted_images.append(bbox_image)
    return extracted_images

def calculate_bmi(weight_kg: float, height_cm: float) -> float:
    height_m = height_cm / 100
    return weight_kg / (height_m ** 2)

def calculate_tdee_mifflin_st_jeor(
    weight_kg: float, height_cm: float, age: int, sex: str, activity_factor: float
) -> float:
    """Mifflin-St Jeor equation. sex: 'male' or 'female'. activity_factor: 1.2 (sedentary)
    to 1.9 (very active) — standard multipliers, don't invent custom ones."""
    if sex == "male":
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age + 5
    elif sex == "female":
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age - 161
    else:
        raise ValueError("sex must be 'male' or 'female'")
    return bmr * activity_factor

def build_structured_facts(meal_nutrition: dict, user_profile: dict = None, rda: dict = None, detected_foods: dict = None) -> dict:
    """Authoritative Structured Nutrition Facts JSON generator (Phase 5).
    Delegates to nutrition_rule_engine with deterministic calculations,
    RNI 2016 reference values, system warnings, and item-level provenance.
    Maintains 100% backward compatibility for existing callers."""
    try:
        from nutrition_rule_engine import build_structured_facts as _engine_build_facts
        return _engine_build_facts(meal_nutrition, user_profile, rda, detected_foods)
    except Exception:
        # Fallback to local calculation if engine unavailable
        goal = user_profile.get("goal", "maintain") if user_profile else "maintain"
        facts = {"deficits": {}, "excesses": {}, "on_target": [], "user_goal": goal}
        if rda:
            for nutrient, consumed in meal_nutrition.items():
                target = rda.get(nutrient)
                if target is None:
                    continue
                pct_of_target = consumed / target * 100
                if pct_of_target < 80:
                    facts["deficits"][nutrient] = {"consumed": consumed, "target": target, "pct": pct_of_target}
                elif pct_of_target > 120:
                    facts["excesses"][nutrient] = {"consumed": consumed, "target": target, "pct": pct_of_target}
                else:
                    facts["on_target"].append(nutrient)
        if detected_foods:
            facts["detected_foods"] = detected_foods
        return facts

def retrieve_context(query: str, detected_foods: dict = None, top_k: int = 3) -> str:
    """
    Retrieve relevant nutrition knowledge chunks from the RAG vector store.

    Embeds the user query (optionally enriched with detected food names),
    searches Qdrant Cloud for the top-k most similar documents, and returns
    a formatted string ready to be injected into the LLM system context.

    Returns an empty string if RAG is unavailable or no relevant chunks found.
    """
    kb = _get_rag_kb()
    if kb is None:
        return ""

    # Enrich query with detected food names for better retrieval precision
    if detected_foods:
        food_names = ", ".join(list(detected_foods.keys())[:4])
        enriched_query = f"{query} {food_names}"
    else:
        enriched_query = query

    chunks = kb.retrieve(enriched_query, top_k=top_k)
    if not chunks:
        return ""

    formatted = "\n\n".join(
        f"[Tài liệu tham khảo {i + 1}]:\n{chunk}" for i, chunk in enumerate(chunks)
    )
    return (
        "\n\n[KIẾN THỨC DINH DƯỠNG THAM KHẢO TỪ CƠ SỞ DỮ LIỆU]:\n"
        f"{formatted}\n"
        "[Tài liệu tham khảo chung. Nếu có dữ liệu định lượng thực tế từ camera, BẮT BUỘC ưu tiên số liệu đo được từ camera thay vì số liệu mẫu 100g trong tài liệu này.]\n"
    )


def generate_nutrition_advice(count_dict_names, total_nutrition):
    provider = resolve_llm_backend()
    
    st.markdown("### 🥗 Đánh Giá Dinh Dưỡng Bữa Ăn")
    advice_placeholder = st.empty()
    advice_placeholder.markdown("*Đang phân tích dữ liệu dinh dưỡng bữa ăn...*")

    # Fetch profile and rda
    user_profile = st.session_state.get("user_profile")
    user_rda = st.session_state.get("user_rda")
    
    # Calculate facts JSON using the rule engine
    facts = build_structured_facts(total_nutrition, user_profile, user_rda, count_dict_names)
    
    # The prompt consists strictly of the structured facts JSON
    import json
    prompt = json.dumps(facts, indent=2, ensure_ascii=False)

    # Phase 5: Decoupled LLM advisory contract
    try:
        from nutrition_rule_engine import get_llm_advisory_contract
        system_context = get_llm_advisory_contract()
    except Exception:
        system_context = (
            "Bạn là một chuyên gia tư vấn dinh dưỡng AI chuyên nghiệp chuyên về ẩm thực Việt Nam.\n"
            "Người dùng sẽ cung cấp cho bạn một chuỗi JSON chứa các dữ liệu thực tế về bữa ăn của họ so với nhu cầu dinh dưỡng khuyến nghị hàng ngày (RDA).\n"
            "Hãy trả lời trực tiếp bằng tiếng Việt, giọng điệu lịch sự, khoa học, thực tế và ngắn gọn dễ hiểu (khoảng 3-4 đoạn ngắn)."
        )

    if provider == "Ollama (Local)":
        ollama_host = st.session_state.get("ollama_host", "http://localhost:11434").rstrip("/")
        model_id = st.session_state.get("ollama_model", "dinhduong-ai")
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_context},
                {"role": "user", "content": prompt}
            ],
            "stream": True,
            "options": {
                "temperature": 0.15,
                "top_p": 0.85,
                "repeat_penalty": 1.15,
                "num_predict": 500
            }
        }
        try:
            import requests
            res = requests.post(f"{ollama_host}/api/chat", json=payload, stream=True, timeout=60)
            if res.status_code == 200:
                response_text = ""
                for line in res.iter_lines():
                    if line:
                        chunk = json.loads(line.decode("utf-8"))
                        msg = chunk.get("message", {})
                        token = msg.get("content", "")
                        if token:
                            response_text += token
                            advice_placeholder.markdown(response_text + "▌")
                final_text = response_text.strip() if response_text.strip() else "*(Không nhận được phản hồi từ mô hình)*"
                advice_placeholder.markdown(final_text)
            else:
                advice_placeholder.markdown(f"❌ Lỗi từ Ollama (Mã lỗi {res.status_code}): {res.text}")
        except Exception as e:
            advice_placeholder.markdown(f"❌ Không thể kết nối tới Ollama tại {ollama_host}: {e}")
        return

    if provider.startswith("Cerebras"):
        cerebras_api_key = get_secret("CEREBRAS_API_KEY")
        if not cerebras_api_key:
            st.info("💡 **Gợi ý**: Chưa cấu hình `CEREBRAS_API_KEY` trong `.streamlit/secrets.toml` hoặc biến môi trường để nhận tư vấn bằng Cerebras.")
            advice_placeholder.empty()
            return

        model_id = st.session_state.get("cerebras_model", "gpt-oss-120b")

        headers = {
            "Authorization": f"Bearer {cerebras_api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_context},
                {"role": "user", "content": prompt}
            ]
        }

        try:
            import requests
            response = requests.post("https://api.cerebras.ai/v1/chat/completions", headers=headers, json=payload)
            if response.status_code == 200:
                response_text = response.json()["choices"][0]["message"]["content"]
                advice_placeholder.markdown(response_text)
            else:
                advice_placeholder.markdown(f"❌ Lỗi từ Cerebras API (Mã lỗi {response.status_code}): {response.text}")
        except Exception as e:
            advice_placeholder.markdown(f"❌ Đã xảy ra lỗi khi kết nối với Cerebras API: {e}")
        return
    if provider == "OpenRouter":
        openrouter_api_key = get_secret("OPENROUTER_API_KEY")
        if not openrouter_api_key:
            st.info("💡 **Gợi ý**: Chưa cấu hình `OPENROUTER_API_KEY` trong `.streamlit/secrets.toml` hoặc biến môi trường để nhận tư vấn bằng OpenRouter.")
            advice_placeholder.empty()
            return

        model_id = st.session_state.get("openrouter_model", "google/gemini-2.5-flash:free")

        headers = {
            "Authorization": f"Bearer {openrouter_api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_context},
                {"role": "user", "content": prompt}
            ],
            "reasoning": {"enabled": True},
            "max_tokens": 4000
        }

        try:
            import requests
            response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
            if response.status_code == 200:
                data = response.json()
                assistant_msg = data["choices"][0]["message"]
                response_text = assistant_msg.get("content", "")
                reasoning_details = assistant_msg.get("reasoning_details")
                
                if reasoning_details:
                    with st.expander("💭 Phân tích chi tiết"):
                        st.write(reasoning_details)
                advice_placeholder.markdown(response_text)
            else:
                advice_placeholder.markdown(f"❌ Lỗi từ OpenRouter API (Mã lỗi {response.status_code}): {response.text}")
        except Exception as e:
            advice_placeholder.markdown(f"❌ Đã xảy ra lỗi khi kết nối với OpenRouter API: {e}")
        return

    # Fall back to Gemini (read from Streamlit secrets or environment variable)
    api_key = get_secret("GEMINI_API_KEY")
    if not api_key:
        st.info("💡 **Gợi ý**: Chưa cấu hình `GEMINI_API_KEY` trong `.streamlit/secrets.toml` hoặc biến môi trường để nhận đánh giá món ăn và phân tích dinh dưỡng tự động từ AI!")
        advice_placeholder.empty()
        return

    working_model = st.session_state.get("working_model_name", "")
    
    # Configure API
    try:
        import google.generativeai as genai
        genai.configure(api_key=api_key)
    except Exception as e:
        advice_placeholder.markdown(f"❌ Lỗi cấu hình API Key: {e}")
        return

    if working_model:
        try:
            model = genai.GenerativeModel(working_model, system_instruction=system_context)
            response = model.generate_content(prompt)
            advice_placeholder.markdown(response.text)
            return
        except Exception:
            st.session_state.working_model_name = ""

    # Fallback search loop
    models_to_try = []
    try:
        models = list(genai.list_models())
        api_names = [m.name.replace("models/", "", 1) for m in models if "generateContent" in m.supported_generation_methods]
        api_names.sort(reverse=True)
        models_to_try = api_names
    except Exception:
        pass

    if not models_to_try:
        models_to_try = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash"]

    for latest in ["gemini-2.5-flash", "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]:
        if latest in models_to_try:
            models_to_try.remove(latest)
        models_to_try.insert(0, latest)

    success = False
    last_error = ""
    response_text = ""
    for model_name in models_to_try:
        try:
            model = genai.GenerativeModel(model_name, system_instruction=system_context)
            response = model.generate_content(prompt)
            response_text = response.text
            success = True
            st.session_state.working_model_name = model_name
            break
        except Exception as e:
            last_error = str(e)
            if "404" in last_error or "429" in last_error or "quota" in last_error.lower() or "not found" in last_error.lower() or "available" in last_error.lower() or "support" in last_error.lower():
                continue
            else:
                break

    if success:
        advice_placeholder.markdown(response_text)
    else:
        advice_placeholder.markdown(f"❌ Đã xảy ra lỗi khi kết nối với Gemini API: {last_error}")

def _find_volume_estimation(volume_estimations, bbox):
    """Match a YOLO box to the volume-pipeline estimation with the largest IoU."""
    best, best_iou = None, 0.0
    x1, y1, x2, y2 = np.ravel(bbox)[:4]
    for est in volume_estimations:
        ex1, ey1, ex2, ey2 = est.bbox
        ix1, iy1 = max(x1, ex1), max(y1, ey1)
        ix2, iy2 = min(x2, ex2), min(y2, ey2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = ((x2 - x1) * (y2 - y1)) + ((ex2 - ex1) * (ey2 - ey1)) - inter
        iou = inter / union if union > 0 else 0.0
        if iou > best_iou:
            best, best_iou = est, iou
    return best if best_iou > 0.5 else None


def _match_suppressed_dish(suppressed_dishes, bbox):
    """Return the suppressed-dish audit record whose bbox best overlaps a YOLO
    box (mixed-plate contradiction heuristic removed it from accounting)."""
    best, best_iou = None, 0.0
    x1, y1, x2, y2 = np.ravel(bbox)[:4]
    for sup in suppressed_dishes or []:
        sb = sup.get("bbox") or [0, 0, 0, 0]
        ex1, ey1, ex2, ey2 = sb[0], sb[1], sb[2], sb[3]
        ix1, iy1 = max(x1, ex1), max(y1, ey1)
        ix2, iy2 = min(x2, ex2), min(y2, ey2)
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        union = ((x2 - x1) * (y2 - y1)) + ((ex2 - ex1) * (ey2 - ey1)) - inter
        iou = inter / union if union > 0 else 0.0
        if iou > best_iou:
            best, best_iou = sup, iou
    return best if best_iou > 0.5 else None


_CALIBRATED_SCALE_SOURCES = ("aruco_marker", "checkerboard")


def _resolve_ui_scale_mode(volume_result):
    """Enforce Section 3.8 / FT-02 contract in the web UI:
    only allow metric volume estimation when a verified physical reference
    (ArUco marker or checkerboard) is detected; otherwise switch cleanly to
    `reference_serving_fallback` instead of plate_heuristic.
    """
    if volume_result is None:
        return None, [], []
    raw_src = getattr(getattr(volume_result, "scale_result", None), "scale_source", None)
    if raw_src in _CALIBRATED_SCALE_SOURCES:
        return (
            raw_src,
            list(getattr(volume_result, "estimations", []) or []),
            list(getattr(volume_result, "suppressed_dishes", []) or []),
        )
    return "reference_serving_fallback", [], []


_SOUP_TOPPING_INGREDIENTS = {
    "Heo quay (Roast pork)",
    "Thit bo (Beef)",
    "Thit heo (Pork)",
    "Thit ga (Chicken)",
    "Thit nuong (Grilled meat)",
    "Cha (Vietnamese pork roll)",
    "Tom (Shrimp)",
    "Muc (Squid)",
    "Ca (Fish)",
    "Cua (Crab)",
    "Dau hu (Tofu)",
    "Trung (Egg)",
    "Long heo (Pork offal)",
    "Bun (Rice vermicelli)",
    "Rau (Vegetables)",
    "Ca chua (Tomato)",
    "Nam (Mushroom)",
}

# Semantic parent -> valid contained ingredients for UI nutrition deduplication.
# Applied ONLY when geometric containment |B_child ∩ B_parent| / |B_child| >= 0.70
# and area(child) < area(parent), so side dishes placed outside the bowl/tray
# (e.g., separate Rau plate, separate Banh mi beside Bo kho, separate Bun plate
# beside Bun cha bowl) are NEVER absorbed.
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
        "Bun (Rice vermicelli)",
        "Dau hu (Tofu)",
        "Cha (Vietnamese pork roll)",
        "Cha gio (Spring rolls)",
        "Thit heo (Pork)",
        "Thit nuong (Grilled meat)",
        "Heo quay (Roast pork)",
        "Rau (Vegetables)",
        "Dua leo (Cucumber)",
        "Chanh (Lime)",
    },
    "Com tam (Broken rice)": {
        "Com (Rice)",
        "Thit nuong (Grilled meat)",
        "Thit heo (Pork)",
        "Thit ga (Chicken)",
        "Heo quay (Roast pork)",
        "Cha (Vietnamese pork roll)",
        "Trung (Egg)",
        "Dua leo (Cucumber)",
        "Ca chua (Tomato)",
        "Dua chua (Pickled vegetables)",
        "Rau (Vegetables)",
    },
    "Com chien ga (Fried rice with chicken)": {
        "Com (Rice)",
        "Thit ga (Chicken)",
        "Trung (Egg)",
        "Cha (Vietnamese pork roll)",
        "Dua leo (Cucumber)",
        "Ca chua (Tomato)",
        "Dua chua (Pickled vegetables)",
        "Rau (Vegetables)",
    },
    "Com chien duong chau (Yangzhou fried rice)": {
        "Com (Rice)",
        "Cha (Vietnamese pork roll)",
        "Tom (Shrimp)",
        "Trung (Egg)",
        "Dua leo (Cucumber)",
        "Ca chua (Tomato)",
        "Ca rot (Carrot)",
        "Rau (Vegetables)",
    },
    "Xoi (Sticky rice)": {
        "Thit ga (Chicken)",
        "Thit heo (Pork)",
        "Thit nuong (Grilled meat)",
        "Heo quay (Roast pork)",
        "Cha (Vietnamese pork roll)",
        "Trung (Egg)",
        "Dua leo (Cucumber)",
        "Dua chua (Pickled vegetables)",
    },
    "Nui xao bo (Stir-fried macaroni with beef)": {
        "Thit bo (Beef)",
        "Trung (Egg)",
        "Ca chua (Tomato)",
        "Dua leo (Cucumber)",
        "Rau (Vegetables)",
    },
    "Banh cuon (Rolled rice pancake)": {
        "Cha (Vietnamese pork roll)",
        "Cha gio (Spring rolls)",
        "Thit nuong (Grilled meat)",
        "Dua leo (Cucumber)",
        "Rau (Vegetables)",
    },
    "Banh mi (Vietnamese baguette sandwich)": {
        "Thit heo (Pork)",
        "Thit nuong (Grilled meat)",
        "Heo quay (Roast pork)",
        "Thit ga (Chicken)",
        "Cha (Vietnamese pork roll)",
        "Trung (Egg)",
        "Dua leo (Cucumber)",
        "Dua chua (Pickled vegetables)",
        "Rau (Vegetables)",
    },
    "Banh xeo (Vietnamese sizzling pancake)": {
        "Tom (Shrimp)",
        "Thit heo (Pork)",
        "Rau (Vegetables)",
        "Dua leo (Cucumber)",
    },
    "Banh trang tron (Rice paper salad)": {
        "Trung (Egg)",
        "Thit bo (Beef)",
        "Rau (Vegetables)",
    },
    "Banh beo (Vietnamese savory steamed rice cake)": {
        "Tom (Shrimp)",
        "Cha (Vietnamese pork roll)",
    },
}


def _bbox_area(b) -> float:
    if not b or len(b) < 4:
        return 0.0
    return max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))


def _bbox_containment(child_b, parent_b) -> float:
    """Fraction of child_b area lying inside parent_b."""
    ca = _bbox_area(child_b)
    if ca <= 0.0 or not parent_b or len(parent_b) < 4:
        return 0.0
    ix1 = max(float(child_b[0]), float(parent_b[0]))
    iy1 = max(float(child_b[1]), float(parent_b[1]))
    ix2 = min(float(child_b[2]), float(parent_b[2]))
    iy2 = min(float(child_b[3]), float(parent_b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / ca


def _absorb_contained_ingredients(raw_entries, containment_thr: float = 0.70):
    """Absorb ingredient detections geometrically contained inside a composite parent dish.

    Prevents double-counting toppings/ingredients that are already part of the
    parent composite dish's 100g NIN nutrition & 3D volume (e.g. Heo quay inside
    Bun mam bowl, or Bun/Dau hu inside Bun dau tray), while keeping separate side
    dishes outside the parent box untouched and preserving full audit metadata.
    """
    n = len(raw_entries)
    if n <= 1:
        return [dict(e, contained_ingredients=list(e.get("contained_ingredients") or [])) for e in raw_entries]

    entries = [dict(e, contained_ingredients=list(e.get("contained_ingredients") or [])) for e in raw_entries]
    absorbed_by = {}

    for ci, child in enumerate(entries):
        c_bbox = child.get("bbox")
        c_area = _bbox_area(c_bbox)
        if c_area <= 0.0:
            continue
        best_parent = None
        best_key = None
        for pi, parent in enumerate(entries):
            if pi == ci:
                continue
            allowed = COMPOSITE_DISH_INGREDIENTS.get(parent["class_name"])
            if not allowed or child["class_name"] not in allowed:
                continue
            p_bbox = parent.get("bbox")
            p_area = _bbox_area(p_bbox)
            if p_area <= c_area:
                continue
            # Never let a reference-only parent swallow a volume-estimated child
            if child.get("has_volume") and not parent.get("has_volume"):
                continue
            cont = _bbox_containment(c_bbox, p_bbox)
            if cont < containment_thr:
                continue
            cand_key = (cont, parent.get("conf", 0), p_area)
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                best_parent = (pi, cont)
        if best_parent is not None:
            absorbed_by[ci] = best_parent

    # Guard against transitive chains (if a parent itself was absorbed, remap to root)
    def _root_parent(idx: int) -> int:
        cur = idx
        seen = set()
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


def _group_yolo_entries_by_class(raw_entries):
    """Group YOLO dish entries with identical `class_name` at PRESENTATION level.

    Pure presentation helper: preserves exact per-detection sums for volume,
    mass, nutrition, and propagates uncertainties via sqrt(sum(std^2)).
    Order follows first appearance of each `class_name`.
    """
    grouped_map = {}
    ordered_keys = []
    for entry in raw_entries:
        cname = entry["class_name"]
        if cname not in grouped_map:
            grouped_map[cname] = []
            ordered_keys.append(cname)
        grouped_map[cname].append(entry)

    merged_list = []
    for cname in ordered_keys:
        parts = grouped_map[cname]
        count = len(parts)
        if count == 1:
            p = parts[0]
            merged_list.append({
                "class_name": cname,
                "display_name": cname,
                "count": 1,
                "conf": p["conf"],
                "serving": p["serving"],
                "nutrition": dict(p["nutrition"]),
                "nutrition_std": dict(p["nutrition_std"]) if p["nutrition_std"] else None,
                "has_volume": p["has_volume"],
                "all_volume": p["has_volume"],
                "volume_cm3": p["volume_cm3"],
                "mass_g": p["mass_g"],
                "mass_std_g": p["mass_std_g"],
                "confidence_level": p["confidence_level"],
                "estimation_method": p["estimation_method"],
                "thumbs": [p["thumb_html"]] if p["thumb_html"] else [],
                "warnings": list(p["warnings"]),
                "contained_ingredients": list(p.get("contained_ingredients") or []),
                "parts": parts,
            })
            continue

        # Aggregate >=2 detections of the same class
        agg_nutr = {}
        agg_std_sq = {}
        has_any_std = False
        for p in parts:
            for k, v in p["nutrition"].items():
                if v is not None:
                    agg_nutr[k] = round(agg_nutr.get(k, 0.0) + float(v), 2)
            if p["nutrition_std"]:
                has_any_std = True
                for k, sv in p["nutrition_std"].items():
                    if sv is not None:
                        agg_std_sq[k] = agg_std_sq.get(k, 0.0) + float(sv) ** 2
        agg_std = (
            {k: round(v ** 0.5, 2) for k, v in agg_std_sq.items()}
            if has_any_std else None
        )

        conf_avg = int(round(sum(p["conf"] for p in parts) / float(count)))
        vol_parts = [p for p in parts if p["has_volume"]]
        all_vol = len(vol_parts) == count
        any_vol = len(vol_parts) > 0

        total_vol = sum(p["volume_cm3"] for p in vol_parts) if any_vol else None
        total_mass = sum(p["mass_g"] for p in vol_parts) if any_vol else None
        total_mass_std = (
            (sum(p["mass_std_g"] ** 2 for p in vol_parts) ** 0.5)
            if any_vol else None
        )

        # Conservative confidence level across parts (low < medium < high)
        _rank = {"low": 0, "medium": 1, "high": 2}
        if vol_parts:
            conf_level = min(
                (p["confidence_level"] or "medium" for p in vol_parts),
                key=lambda lv: _rank.get(lv, 1),
            )
            methods = sorted({p["estimation_method"] for p in vol_parts if p["estimation_method"]})
            est_method = ", ".join(methods)
        else:
            conf_level = None
            est_method = ""

        if all_vol:
            serving = (
                f"gộp {count} phần · khẩu phần ước lượng "
                f"{total_mass:.0f} ± {total_mass_std:.0f} g"
            )
        elif any_vol:
            serving = (
                f"gộp {count} phần ({len(vol_parts)} ước lượng thể tích, "
                f"{count - len(vol_parts)} khẩu phần tham chiếu)"
            )
        else:
            base_serv = ui.vi_serving(parts[0]["serving"])
            serving = f"gộp {count} × {base_serv}"

        seen_w = set()
        dedup_warnings = []
        for p in parts:
            for w in p["warnings"]:
                w_clean = w.replace("⚠", "").strip()
                if w_clean and w_clean not in seen_w:
                    seen_w.add(w_clean)
                    dedup_warnings.append(w_clean)

        all_contained = []
        for p in parts:
            all_contained.extend(p.get("contained_ingredients") or [])

        merged_list.append({
            "class_name": cname,
            "display_name": f"{cname} ×{count}",
            "count": count,
            "conf": conf_avg,
            "serving": serving,
            "nutrition": agg_nutr,
            "nutrition_std": agg_std,
            "has_volume": any_vol,
            "all_volume": all_vol,
            "volume_cm3": total_vol,
            "mass_g": total_mass,
            "mass_std_g": total_mass_std,
            "confidence_level": conf_level,
            "estimation_method": est_method,
            "thumbs": [p["thumb_html"] for p in parts if p["thumb_html"]],
            "warnings": dedup_warnings,
            "contained_ingredients": all_contained,
            "parts": parts,
        })
    return merged_list


def _show_volume_visualizations(volume_result):
    """Hiển thị các ảnh phân tích của volume pipeline: segmentation, depth, scale."""
    if volume_result is None:
        return
    _seg_used = getattr(volume_result, "seg_backend_used", "") or ""
    _seg_short = (
        "MobileSAM" if _seg_used == "MobileSAMSegmenter"
        else "FoodSAM" if _seg_used == "FoodSAMSegmenter"
        else "SAM2"
    )
    panels = [
        (getattr(volume_result, "mask_overlay_b64", None),
         f"Phân đoạn món ăn ({_seg_short})"),
        (getattr(volume_result, "depth_colored_b64", None),
         "Bản đồ độ sâu (Depth Anything V2)"),
        (getattr(volume_result, "scale_overlay_b64", None),
         "Thước đo tỷ lệ (mm/px)"),
    ]
    panels = [(b64, cap) for b64, cap in panels if b64]
    if not panels:
        return
    st.markdown('<div class="section-title">🔬 Phân tích khối lượng ảnh</div>'
                '<div class="section-sub">Kết quả phân đoạn, bản đồ độ sâu và thước đo '
                'tỷ lệ được dùng để ước lượng khẩu phần.</div>', unsafe_allow_html=True)
    cols = st.columns(len(panels), gap="small")
    for col, (b64, caption) in zip(cols, panels):
        with col:
            img = Image.open(io.BytesIO(base64.b64decode(b64)))
            st.image(np.asarray(img), caption=caption)


def detect_image_result(detected_image, model, source_image=None, image_path=None,
                        bbox_scale=None, yolo_time_s=None):
    boxes = detected_image[0].boxes
    # Cross-class duplicates removed by the detector (audit trail only — a
    # suppressed hypothesis never contributed nutrition).
    cross_class_suppressed = list(
        getattr(detected_image[0], "suppressed_cross_class", []) or [])
    if cross_class_suppressed:
        st.session_state["suppressed_cross_class"] = cross_class_suppressed
    import pipeline_config as _pc
    seg_backend = st.session_state.get(
        "seg_backend", getattr(_pc, "SEGMENTATION_BACKEND", "mobilesam")
    )

    # FoodSAM ingredient recovery: with ZERO YOLO boxes the FoodSAM backend
    # can still produce nutrition from SETR semantic components (HomeCook
    # YOLO-miss case) — don't short-circuit into the empty state.
    foodsam_recovery = (
        not boxes
        and source_image is not None
        and seg_backend == "foodsam"
    )

    if boxes or foodsam_recovery:
        detected_img_arr_RGB = detected_image[0].plot()[:, :, ::1]
        detected_img_arr_BGR = detected_image[0].plot()[:, :, ::-1]
        fig_detected = create_fig(detected_img_arr_BGR, detected=True)
        st.plotly_chart(fig_detected, width="stretch")

        current_time = datetime.datetime.now()
        time_format = current_time.strftime("%d-%m-%Y")

        # ── Volume-based portion estimation (Image tab) ──
        # Falls back to fixed per-serving nutrition when unavailable or failed.
        volume_result = None
        volume_estimations = []
        volume_status_note = ""
        suppressed_dishes = []
        volume_time_s = None
        if source_image is not None:
            import volume_integration
            if volume_integration.volume_pipeline_available(seg_backend):
                t_volume_start = time.time()
                try:
                    backend_label = (
                        "FoodSAM (SAM2 + SETR + nguyên liệu)" if seg_backend == "foodsam"
                        else "MobileSAM" if seg_backend == "mobilesam"
                        else "SAM2"
                    )
                    time_hint = ("hơn 1 phút" if seg_backend == "foodsam" else "~5-15 giây" if seg_backend == "mobilesam" else "~1 phút")
                    with st.spinner(f"Đang ước lượng khẩu phần ({backend_label} "
                                    "+ chiều sâu — có thể mất tới " + time_hint + ")..."):
                        v_dets = volume_integration.extract_yolo_detections(
                            detected_image,
                            class_names,
                            bbox_scale=bbox_scale,
                            min_confidence=0.0,
                        )
                        volume_result = volume_integration.estimate_nutrition_volume(
                            source_image, v_dets, image_path, backend=seg_backend
                        )
                except Exception as e:
                    print(f"[Volume] Pipeline error: {e}")
                    volume_result = None
                # Đo cả trường hợp lỗi/timeout để hiển thị thời gian đã trôi
                volume_time_s = time.time() - t_volume_start
            else:
                volume_integration.last_error = (
                    f"Backend '{seg_backend}' chưa sẵn sàng" if seg_backend != "sam2"
                    else "Volume pipeline dependencies unavailable")
            effective_scale_source = None
            if volume_result is not None:
                effective_scale_source, volume_estimations, suppressed_dishes = (
                    _resolve_ui_scale_mode(volume_result)
                )
                volume_status_note = ui.volume_note_html(
                    effective_scale_source,
                    requested_backend=seg_backend,
                    backend_used=getattr(volume_result, "seg_backend_used", ""),
                    fallback_used=getattr(volume_result, "seg_fallback_used", False),
                    seg_error=getattr(volume_result, "seg_error", None))
            else:
                volume_status_note = ui.volume_note_html(
                    None, error=getattr(volume_integration, "last_error", None),
                    requested_backend=seg_backend)


        # with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg', dir='/tmp') as img_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix='.jpg', dir=tempfile.gettempdir()) as img_file:
            img_filename = img_file.name
            cv2.imwrite(img_filename, detected_img_arr_RGB)
        with open(img_filename, 'rb') as file:
            the_img = file.read()
        
            detection_results = ""
            count_results = ""
            count_dict = {}
            food_names = []
            nutrition_data = []
            confidences = []
            counts = []
            items = []
            raw_yolo_entries = []
            matched_estimation_ids = set()
            total_nutrition = _new_total_nutrition()

            total_nutrition_std = {key: 0.0 for key in total_nutrition}

            total_nutrition_placeholder = st.empty()
            
            for r in detected_image[0]:
                for box in r.boxes:
                    class_id = int(box.cls[0].item())
                    class_name = class_names[int(class_id)]["name"] 
                    food_names.append(class_name)
                    conf = int(round(box.conf[0].item(), 2)*100)
                    confidences.append(conf)
                    serving = class_names[int(class_id)]["serving_type"]

                    if isinstance(box.xyxy, torch.Tensor):
                        boxes = box.xyxy.cpu().numpy()
                    else:
                        boxes = box.xyxy.numpy()
                
                    image_np = r.orig_img 
                    
                    bounding_box_images = extract_bounding_box_image(image_np, boxes)

                    bbox_image_html = ""
                    if bounding_box_images:
                        bbox_image = bounding_box_images[0]
                        bbox_image_pil = Image.fromarray(cv2.cvtColor(bbox_image, cv2.COLOR_BGR2RGB))

                        buffered = io.BytesIO()
                        bbox_image_pil.save(buffered, format="JPEG")
                        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                        bbox_image_html = ui.thumb_img(img_str)

                    

                    if class_id in count_dict:
                        count_dict[class_id] += 1
                    else:
                        count_dict[class_id] = 1

                    thumb_html = bbox_image_html

                    if class_name == "Con nguoi (Human)":
                        items.append((f"🙋 Con người · {conf}%",
                                      f"<div class='dish-human'>🙋 Phát hiện <b>Con người</b> — "
                                      f"độ tin cậy <b>{conf}%</b></div>"))

                    else:
                        # Volume estimations live in the SOURCE image's
                        # coordinates (aspect-preserving); YOLO boxes here are
                        # in the 640x640 display space — rescale before IoU
                        # matching or every match fails and items fall back
                        # to reference servings.
                        if bbox_scale is not None:
                            sx, sy = bbox_scale
                            match_box = (boxes[0][0] * sx, boxes[0][1] * sy,
                                         boxes[0][2] * sx, boxes[0][3] * sy)
                        else:
                            match_box = boxes[0]
                        # Mixed-plate contradiction: this YOLO hypothesis was
                        # removed from accounting — show the audit card, never
                        # per-serving nutrition for it.
                        sup = _match_suppressed_dish(suppressed_dishes, match_box)
                        if sup is not None:
                            card_html = ui.dish_card(
                                class_name, conf,
                                "món bị ẩn (mixed-plate contradiction)",
                                thumb_html, "",
                                "<span class='portion-data-note'>⚠️ Giả thuyết món "
                                f"<b>{class_name}</b> mâu thuẫn với thành phần "
                                "FoodSAM phát hiện — dinh dưỡng ước lượng từ "
                                "các nguyên liệu bên dưới.</span>")
                            items.append((f"⚠️ {class_name} · {conf}% — món bị ẩn",
                                          card_html))
                            continue
                        volume_est = _find_volume_estimation(volume_estimations, match_box)
                        if volume_est is not None:
                            matched_estimation_ids.add(id(volume_est))
                        if volume_est is not None and volume_est.nutrition:
                            nutrition = dict(volume_est.nutrition)
                            nutrition_std = dict(volume_est.nutrition_std)
                            serving = (f"khẩu phần ước lượng {volume_est.mass_g:.0f} ± "
                                       f"{volume_est.mass_std_g:.0f} g")
                            # Dùng ảnh crop có segmentation mask + nhãn thay cho bbox trơn
                            if getattr(volume_est, "crop_b64", None):
                                thumb_html = ui.thumb_img(volume_est.crop_b64)
                            has_volume = True
                            vol_cm3 = float(volume_est.volume_cm3)
                            mass_g = float(volume_est.mass_g)
                            mass_std_g = float(volume_est.mass_std_g)
                            conf_level = volume_est.confidence_level
                            est_method = volume_est.estimation_method
                            est_warnings = list(volume_est.warnings or [])
                        else:
                            nutrition = dict(class_names[int(class_id)]["nutrition"])
                            nutrition_std = None
                            serving = class_names[int(class_id)]["serving_type"]
                            has_volume = False
                            vol_cm3 = None
                            mass_g = None
                            mass_std_g = None
                            conf_level = None
                            est_method = ""
                            est_warnings = []
                        if nutrition:
                            raw_yolo_entries.append({
                                "class_name": class_name,
                                "conf": conf,
                                "serving": serving,
                                "nutrition": nutrition,
                                "nutrition_std": nutrition_std,
                                "has_volume": has_volume,
                                "volume_cm3": vol_cm3,
                                "mass_g": mass_g,
                                "mass_std_g": mass_std_g,
                                "confidence_level": conf_level,
                                "estimation_method": est_method,
                                "warnings": est_warnings,
                                "thumb_html": thumb_html,
                                "bbox": [int(round(float(v))) for v in match_box[:4]],
                            })

            # ── 1. Gộp nguyên liệu nằm gọn bên trong món tổng hợp (ngữ nghĩa + hình học) ──
            # Ví dụ: Heo quay nằm trong tô Bún mắm, hoặc Bún/Đậu hũ nằm trong khay Bún đậu.
            # Tránh đếm trùng khối lượng/calo mà vẫn giữ truy vết đầy đủ trên thẻ + CSV/JSON.
            active_yolo_entries = _absorb_contained_ingredients(raw_yolo_entries, containment_thr=0.70)

            for active_e in active_yolo_entries:
                e_nutr = active_e["nutrition"]
                e_std = active_e["nutrition_std"]
                for key in total_nutrition:
                    if key in e_nutr:
                        total_nutrition[key] += e_nutr[key]
                        if e_std and key in e_std:
                            prev_sq = total_nutrition_std[key] ** 2
                            total_nutrition_std[key] = (
                                (prev_sq + e_std[key] ** 2) ** 0.5
                            )

            # ── 2. Gộp các YOLO detection trùng class_name ở tầng hiển thị ──
            # Bảo toàn 100% tổng dinh dưỡng & bất định (sqrt(sum(std^2)));
            # chỉ gom các thẻ/dòng trùng tên thành 1 mục "Tên món ×N".
            for g in _group_yolo_entries_by_class(active_yolo_entries):
                g_nutr = g["nutrition"]
                g_serving = ui.vi_serving(g["serving"])
                chips = []
                for nutrient in ["Calories", "Protein", "Fat", "Saturates", "Sugar", "Salt"]:
                    color, desc = get_nutri_score_color(nutrient, g_nutr.get(nutrient), g_serving)
                    chips.append(_nutri_chip(nutrient, g_nutr.get(nutrient), color, desc))

                portion_note = ""
                if g["has_volume"]:
                    portion_note = ui.portion_badge_html(
                        g["volume_cm3"], g["mass_g"], g["mass_std_g"], g["confidence_level"]
                    )
                if g["count"] > 1:
                    part_bits = []
                    for pi, p in enumerate(g["parts"], 1):
                        if p["has_volume"]:
                            part_bits.append(f"#{pi}: {p['mass_g']:.0f} g ({p['conf']}%)")
                        else:
                            part_bits.append(f"#{pi}: tham chiếu ({p['conf']}%)")
                    sep = "<br>" if portion_note else ""
                    portion_note += (
                        f"{sep}<span class='portion-data-note'>📦 Gộp {g['count']} vùng: "
                        + " · ".join(part_bits)
                        + "</span>"
                    )
                if g.get("contained_ingredients"):
                    ing_bits = [
                        f"{ci['class_name'].split('(')[0].strip()} ({ci['conf']}%)"
                        for ci in g["contained_ingredients"]
                    ]
                    sep = "<br>" if portion_note else ""
                    portion_note += (
                        f"{sep}<span class='portion-data-note'>🧩 Đã tính gộp thành phần bên trong: "
                        + ", ".join(ing_bits)
                        + "</span>"
                    )
                if g["warnings"]:
                    shown = " · ".join(
                        w.replace("⚠", "").strip() for w in g["warnings"][:2]
                    )
                    sep = "<br>" if portion_note else ""
                    portion_note += f"{sep}<span class='portion-data-note'>⚠ {shown}</span>"

                if len(g["thumbs"]) <= 1:
                    thumbs_html = g["thumbs"][0] if g["thumbs"] else ""
                else:
                    extra_cnt = len(g["thumbs"]) - 3
                    thumb_row = "".join(g["thumbs"][:3])
                    extra_badge = (
                        f"<span class='dish-conf'>+{extra_cnt}</span>" if extra_cnt > 0 else ""
                    )
                    thumbs_html = (
                        f"<div style='display:flex;gap:6px;align-items:center;flex-wrap:wrap;'>"
                        f"{thumb_row}{extra_badge}</div>"
                    )

                item_label = (
                    f"🍜 {g['display_name']} · {g['conf']}% — "
                    f"{g_nutr.get('Calories', 0):.0f} kcal"
                )
                card_html = ui.dish_card(
                    g["display_name"], g["conf"], g_serving,
                    thumbs_html, "".join(chips), portion_note,
                )
                items.append((item_label, card_html))

                portion_mass = (
                    f"{g['mass_g']:.0f} ± {g['mass_std_g']:.0f} g"
                    if g["has_volume"] else ""
                )
                portion_volume = (
                    f"{g['volume_cm3']:.0f} cm³"
                    if g["has_volume"] else ""
                )
                row_item = {
                    "name": g["display_name"],
                    "class_name": g["class_name"],
                    "count": g["count"],
                    "serving": g_serving,
                    "conf": g["conf"],
                    "nutrition": {k: g_nutr.get(k) for k in _NUTRIENT_ORDER},
                    "mass": portion_mass,
                    "volume": portion_volume,
                    "method": g["estimation_method"],
                    "bbox": g["parts"][0].get("bbox") if g["count"] == 1 else None,
                }
                if g["count"] > 1:
                    row_item["parts"] = [
                        {
                            "instance_idx": idx_p,
                            "conf": p["conf"],
                            "serving": ui.vi_serving(p["serving"]),
                            "mass": f"{p['mass_g']:.0f} ± {p['mass_std_g']:.0f} g" if p["has_volume"] else "",
                            "volume": f"{p['volume_cm3']:.0f} cm³" if p["has_volume"] else "",
                            "nutrition": {k: p["nutrition"].get(k) for k in _NUTRIENT_ORDER},
                            "calories": p["nutrition"].get("Calories"),
                            "method": p["estimation_method"],
                            "bbox": p.get("bbox"),
                        }
                        for idx_p, p in enumerate(g["parts"], 1)
                    ]
                if g.get("contained_ingredients"):
                    row_item["contained_ingredients"] = g["contained_ingredients"]
                nutrition_data.append(row_item)

            # ── FoodSAM ingredient extras (không có YOLO box) ──
            # Group per-class at PRESENTATION level only; totals stay the sum
            # of per-component estimations.
            extras_grouped = {}
            for est in volume_estimations:
                if getattr(est, "source", "yolo") != "foodsam_ingredient":
                    continue
                if id(est) in matched_estimation_ids:
                    continue
                g = extras_grouped.setdefault(est.class_name, {
                    "count": 0, "mass": 0.0, "mass_std": 0.0,
                    "volume": 0.0, "nutrition": {}, "nutrition_std": {},
                    "thumbs": [], "purity": [],
                })
                g["count"] += 1
                g["mass"] += est.mass_g
                g["mass_std"] = (g["mass_std"] ** 2 + est.mass_std_g ** 2) ** 0.5
                g["volume"] += est.volume_cm3
                for key, value in est.nutrition.items():
                    g["nutrition"][key] = g["nutrition"].get(key, 0) + value
                for key, value in (est.nutrition_std or {}).items():
                    g["nutrition_std"][key] = (
                        g["nutrition_std"].get(key, 0) ** 2 + value ** 2) ** 0.5
                if getattr(est, "crop_b64", None):
                    g["thumbs"].append(est.crop_b64)
                if getattr(est, "semantic_purity", None) is not None:
                    g["purity"].append(est.semantic_purity)
                # per-component rows go to exports
                nutrition_data.append({
                    "name": est.class_name,
                    "serving": f"FoodSAM ingredient ({est.component_id})",
                    "conf": int(round((est.semantic_purity or 0) * 100)),
                    "nutrition": {k: est.nutrition.get(k) for k in _NUTRIENT_ORDER},
                    "mass": f"{est.mass_g:.0f} ± {est.mass_std_g:.0f} g",
                    "volume": f"{est.volume_cm3:.0f} cm³",
                    "method": est.estimation_method,
                })

            for class_name, g in extras_grouped.items():
                purity_avg = (sum(g["purity"]) / len(g["purity"])) if g["purity"] else None
                label = (f"🥗 {class_name} ×{g['count']} — "
                         f"{g['nutrition'].get('Calories', 0):.0f} kcal")
                portion_note = ui.portion_badge_html(
                    g["volume"], g["mass"], g["mass_std"], "medium")
                thumb_html = ui.thumb_img(g["thumbs"][0]) if g["thumbs"] else ""
                card_html = ui.dish_card(
                    f"{class_name} ×{g['count']}",
                    int(round((purity_avg or 0) * 100)),
                    "FoodSAM ingredient — ngoài bbox YOLO",
                    thumb_html,
                    "".join(
                        _nutri_chip(n, g["nutrition"].get(n), *get_nutri_score_color(
                            n, g["nutrition"].get(n), f"{g['mass']:.0f} g"))
                        for n in ["Calories", "Protein", "Fat", "Saturates", "Sugar", "Salt"]
                    ),
                    portion_note,
                )
                items.append((label, card_html))

                for key in total_nutrition:
                    if key in g["nutrition"]:
                        total_nutrition[key] += g["nutrition"][key]
                        std_sq = g["nutrition_std"].get(key, 0) ** 2
                        prev_sq = total_nutrition_std[key] ** 2
                        total_nutrition_std[key] = (prev_sq + std_sq) ** 0.5


            # ── Hiển thị kết quả ──
            if not items and foodsam_recovery:
                st.info(
                    "🥗 YOLO không phát hiện món — FoodSAM cũng không tìm thấy "
                    "nguyên liệu đã map (trứng, cơm, rau...) trong ảnh này. "
                    "Thử ảnh chụp gần và đủ sáng hơn."
                )
            time_html = ui.time_note_html(
                yolo_s=yolo_time_s,
                pipeline_s=volume_time_s,
                backend_label=(
                    "FoodSAM" if seg_backend == "foodsam"
                    else "MobileSAM" if seg_backend == "mobilesam"
                    else "SAM2"
                )
                if volume_time_s is not None else None,
            )
            total_nutrition_placeholder.markdown(
                volume_status_note + time_html + _totals_kpi_row(total_nutrition, total_nutrition_std),
                unsafe_allow_html=True)
            ui.render_medical_disclaimer(context="Kết quả ước lượng khối lượng")

            _show_volume_visualizations(volume_result)

            col_chart, col_rda = st.columns([1, 1.15], gap="large")
            with col_chart:
                st.markdown('<div class="section-title">🍩 Tỷ lệ macro bữa ăn</div>',
                            unsafe_allow_html=True)
                st.plotly_chart(ui.donut_macro_fig(
                    total_nutrition.get("Protein", 0),
                    total_nutrition.get("Fat", 0),
                    total_nutrition.get("Carbs", 0),
                    total_nutrition.get("Calories", 0)), width="stretch")
            with col_rda:
                st.markdown('<div class="section-title">🎯 So với nhu cầu hằng ngày</div>',
                            unsafe_allow_html=True)
                user_rda_scan = st.session_state.get("user_rda")
                if user_rda_scan:
                    st.markdown(ui.rda_panel(total_nutrition, user_rda_scan), unsafe_allow_html=True)
                else:
                    st.info("💡 Nhập hồ sơ sức khỏe ở tab **Thể trạng** để so sánh bữa ăn "
                            "với mục tiêu dinh dưỡng của bạn.")

            # Bảng dữ liệu chi tiết từng món
            st.markdown('<div class="section-title">📋 Bảng dinh dưỡng chi tiết</div>',
                        unsafe_allow_html=True)
            df_rows = [{
                "Món ăn": d["name"],
                "Tin cậy (%)": d["conf"],
                "Khẩu phần": d["serving"],
                "Khối lượng (g)": d["mass"] or "Cần ArUco",
                "Thể tích (cm³)": d["volume"] or "Cần ArUco",
                "Calo (kcal)": d["nutrition"]["Calories"],
                "Protein (g)": d["nutrition"]["Protein"],
                "Carb (g)": d["nutrition"]["Carbs"],
                "Chất béo (g)": d["nutrition"]["Fat"],
                "Bão hòa (g)": d["nutrition"]["Saturates"],
                "Đường (g)": d["nutrition"]["Sugar"],
                "Muối (g)": d["nutrition"]["Salt"],
                "Phương pháp": d["method"],
            } for d in nutrition_data]
            if df_rows:
                st.dataframe(pd.DataFrame(df_rows), width="stretch", hide_index=True)
            else:
                st.info("Chỉ phát hiện con người trong ảnh — không có món ăn nào để thống kê.")

            # Chi tiết từng món
            st.markdown('<div class="section-title">🍽️ Chi tiết từng món</div>'
                        '<div class="section-sub">Màu của chip thể hiện mức độ dinh dưỡng theo '
                        'hệ thống đèn giao thông.</div>', unsafe_allow_html=True)
            for item_label, card_html in items:
                with st.expander(item_label):
                    st.markdown(card_html, unsafe_allow_html=True)

            # ── Tải xuống: ảnh / CSV / JSON ──
            # CSV xuất cả dòng tổng hợp nhóm ("group"/"single") lẫn dòng chi tiết từng
            # detection ("instance") khi một lớp có >=2 vùng để bảo toàn khả năng truy vết.
            csv_headers = ["Loại dòng", "Nhóm món", "Tên món", "Khẩu phần", "Tin cậy (%)",
                           "Calo (kcal)", "Protein (g)", "Carb (g)", "Chất béo (g)",
                           "Bão hòa (g)", "Đường (g)", "Muối (g)",
                           "Khối lượng (g)", "Thể tích (cm³)", "Phương pháp ước lượng",
                           "Bbox (x1,y1,x2,y2)"]
            with tempfile.NamedTemporaryFile(delete=False, suffix='.csv', dir=tempfile.gettempdir()) as csv_file:
                csv_filename = csv_file.name
            with open(csv_filename, mode='w', newline='', encoding='utf-8-sig') as file:
                writer = csv.writer(file)
                writer.writerow(csv_headers)
                for grp_idx, d in enumerate(nutrition_data, 1):
                    n = d["nutrition"]
                    parts = d.get("parts") or []
                    row_type = "group" if len(parts) > 1 else "single"
                    grp_id = f"G{grp_idx}:{d.get('class_name') or d['name']}"
                    bbox_str = ",".join(str(v) for v in d["bbox"]) if d.get("bbox") else ""
                    writer.writerow([row_type, grp_id, d["name"], d["serving"], d["conf"],
                                     n["Calories"], n["Protein"], n["Carbs"], n["Fat"],
                                     n["Saturates"], n["Sugar"], n["Salt"],
                                     d["mass"], d["volume"], d["method"], bbox_str])
                    for p in parts:
                        pn = p.get("nutrition") or {}
                        pb = ",".join(str(v) for v in p["bbox"]) if p.get("bbox") else ""
                        writer.writerow(["instance", grp_id,
                                         f"{d.get('class_name') or d['name']} #{p.get('instance_idx', '')}",
                                         p.get("serving", ""), p.get("conf", ""),
                                         pn.get("Calories"), pn.get("Protein"), pn.get("Carbs"),
                                         pn.get("Fat"), pn.get("Saturates"), pn.get("Sugar"),
                                         pn.get("Salt"), p.get("mass", ""), p.get("volume", ""),
                                         p.get("method", ""), pb])
                    for ci in (d.get("contained_ingredients") or []):
                        cb = ",".join(str(v) for v in ci["bbox"]) if ci.get("bbox") else ""
                        writer.writerow(["contained", grp_id,
                                         ci["class_name"],
                                         f"đã tính gộp trong món cha (containment={ci['containment']:.0%})",
                                         ci.get("conf", ""),
                                         "", "", "", "", "", "", "",
                                         "", "", "contained_in_parent", cb])
            with open(csv_filename, 'rb') as file:
                the_csv = file.read()

            count_dict_names = {}
            for active_e in active_yolo_entries:
                cn = active_e["class_name"]
                count_dict_names[cn] = count_dict_names.get(cn, 0) + 1
            for extra_cn, extra_g in extras_grouped.items():
                count_dict_names[extra_cn] = count_dict_names.get(extra_cn, 0) + extra_g["count"]

            json_payload = {
                "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
                "profile": st.session_state.get("user_profile"),
                "daily_targets": st.session_state.get("user_rda"),
                "seg_backend": st.session_state.get("seg_backend", "sam2"),
                "scale_source": effective_scale_source,
                "total_nutrition": total_nutrition,
                "total_nutrition_std": total_nutrition_std,
                "items": nutrition_data,
                "suppressed_cross_class": cross_class_suppressed,
            }
            the_json = json.dumps(json_payload, ensure_ascii=False, indent=2).encode("utf-8")

        col1, col2, col3 = st.columns(3, gap="large")
        with col1:
            download_pic = st.download_button(label="📷 Ảnh dự đoán (JPG)",
                                    data=the_img,
                                    mime="image/jpg",
                                    file_name=f"{time_format}.jpg",
                                    width="stretch",
                                    key=f"download_pic_button_{time_format}")
            if download_pic:
                os.remove(img_filename)
        with col2:
            download_csv = st.download_button(label="📊 Kết quả dự đoán (CSV)",
                               data=the_csv,
                               file_name=f"{time_format}.csv",
                               width="stretch",
                               key=f"download_csv_button_{time_format}")
            if download_csv:
                os.remove(csv_filename)
        with col3:
            download_json = st.download_button(label="🧾 Dữ liệu đầy đủ (JSON)",
                               data=the_json,
                               mime="application/json",
                               file_name=f"{time_format}.json",
                               width="stretch",
                               key=f"download_json_button_{time_format}")
        st.divider()

        st.session_state.last_detected_dishes = count_dict_names
        st.session_state.last_total_nutrition = total_nutrition
        st.session_state.last_nutrition_items = nutrition_data

        st.info("💡 Đã lưu bữa ăn vừa quét — chuyển sang tab **💬 Tư vấn dinh dưỡng** để xem nhận xét và gợi ý các món ăn tiếp theo.")

    else:
        st.markdown(ui.no_food_alert(), unsafe_allow_html=True)


def _nms_class_aware(boxes, scores, classes, iou_thr=0.55):
    """Greedy NMS kept per class over one merged box pool (xyxy, numpy)."""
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
    """Cross-class duplicate suppression (class-agnostic NMS stage).

    Runs AFTER `_nms_class_aware` and removes lower-confidence boxes of a
    DIFFERENT class overlapping a higher-confidence box with IoU >= iou_thr.
    One dish region can carry two near-identical class hypotheses (the
    ultralytics NMS is class-aware, so both survive); the duplicate then
    matches the same volume estimation and its nutrition is double-counted
    (reproduced on bun-rieu (1).jpg: Bun bo Hue 0.955 + Bun rieu 0.354,
    IoU 0.988). Same-class pairs are left to `_nms_class_aware`.

    Greedy over confidence-descending order, so the outcome is independent
    of input order. Returns (kept_indices, records) where each record is
    {class_name, confidence, bbox, kept_class, kept_confidence, iou, reason}.
    """
    n = len(boxes)
    order = np.argsort(-np.asarray(scores, dtype=np.float64))
    suppressed = np.zeros(n, dtype=bool)
    keep = []
    records = []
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
            ix1 = max(ax1, boxes[j][0])
            iy1 = max(ay1, boxes[j][1])
            ix2 = min(ax2, boxes[j][2])
            iy2 = min(ay2, boxes[j][3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            area_j = max((boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1]), 1e-9)
            iou = inter / max(area_i + area_j - inter, 1e-9)
            if iou >= iou_thr:
                suppressed[j] = True
                records.append({
                    "class_name": _class_display_name(classes[j]),
                    "confidence": float(scores[j]),
                    "bbox": [float(v) for v in boxes[j]],
                    "kept_class": _class_display_name(classes[i]),
                    "kept_confidence": float(scores[i]),
                    "iou": float(iou),
                    "reason": "cross_class_duplicate",
                })
    return np.array(sorted(keep), dtype=int), records


def _class_display_name(class_id):
    c = class_names[int(class_id)]
    return c["name"] if isinstance(c, dict) else str(c)


def _map_boxes_exif_to_upright(xyxy, orientation, w_raw, h_raw):
    """Map boxes from raw-stored pixel coordinates to upright coordinates.

    Applies the same geometric transform ImageOps.exif_transpose performs for
    the given EXIF orientation tag (1-8); orientations 5-8 additionally swap
    width/height. Returns (mapped_xyxy, (w_upright, h_upright)).
    """
    xyxy = np.asarray(xyxy, dtype=np.float64).reshape(-1, 4)
    if orientation == 1:
        return xyxy.copy(), (w_raw, h_raw)

    def map_point(x, y):
        if orientation == 2:
            return w_raw - x, y
        if orientation == 3:
            return w_raw - x, h_raw - y
        if orientation == 4:
            return x, h_raw - y
        if orientation == 5:
            return y, x
        if orientation == 6:
            return h_raw - y, x
        if orientation == 7:
            return h_raw - y, w_raw - x
        if orientation == 8:
            return y, w_raw - x
        raise ValueError(f"unsupported EXIF orientation: {orientation}")

    out = np.empty_like(xyxy)
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        nx1, ny1 = map_point(x1, y1)
        nx2, ny2 = map_point(x2, y2)
        out[i] = (min(nx1, nx2), min(ny1, ny2), max(nx1, nx2), max(ny1, ny2))
    if orientation >= 5:
        return out, (h_raw, w_raw)
    return out, (w_raw, h_raw)


def predict_with_dual_preresize(model, pil_image, conf, imgsz=640,
                                suppress_cross_class=None,
                                suppress_cross_class_iou=None):
    """Detect via two PIL anti-aliased pre-resizes (stretch + letterbox), merged.

    Ultralytics letterboxes with cv2.INTER_LINEAR, which aliases on
    multi-megapixel photos and suppresses texture-dependent classes — on a
    4000x1800 SupCua shot the same geometry scores 0.155 via the internal
    cv2 path vs 0.917 with a PIL BILINEAR pre-resize. The two geometries
    rescue different dishes (round bowls need undistorted letterbox, spread
    table shots detect better stretched), so both run and merge.

    Every box is inverse-mapped exactly once back to pil_image coordinates
    (stretch: independent x/y scale; letterbox: uniform scale + pad) and the
    pool is combined with class-aware NMS. The returned [Results] has the
    same semantics as predict() on pil_image directly — boxes in
    original-image coordinates, orig_img = the upright RGB frame — so
    plotting, bbox crops and the volume path (bbox_scale) stay unchanged.

    Cross-class duplicate suppression (class-agnostic NMS) runs after the
    class-aware NMS: lower-confidence boxes of a different class overlapping
    a kept box with IoU >= threshold are removed, and the removed hypotheses
    are attached to the Results as `suppressed_cross_class` records. Without
    it, one dish region can reach the volume path twice under two class
    labels and its nutrition is counted twice (post-freeze correctness fix;
    threshold validation: evaluation_final/post_freeze/).
    suppress_cross_class: None = pipeline_config.CROSS_CLASS_SUPPRESS_ENABLED,
    False = off (reproduces the frozen baseline), True = force on.
    suppress_cross_class_iou: None = pipeline_config.CROSS_CLASS_SUPPRESS_IOU,
    else an explicit IoU threshold override.

    A third run over the raw (un-transposed) pixel orientation was evaluated
    and REJECTED: on out-of-distribution orientations the model hallucinates
    on background near the image edges (measured: high-confidence "Sup cua"
    on plain table, "Pho" on a sink), and every raw-only box that survived
    the class-level metrics was a position false positive under visual
    audit. _map_boxes_exif_to_upright remains for the evaluation tooling.
    """
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")
    w, h = pil_image.size

    stretch_img = pil_image.resize((imgsz, imgsz), Image.BILINEAR)
    r = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    pad_x, pad_y = (imgsz - nw) // 2, (imgsz - nh) // 2
    letter_img = Image.new("RGB", (imgsz, imgsz), (114, 114, 114))
    letter_img.paste(pil_image.resize((nw, nh), Image.BILINEAR), (pad_x, pad_y))

    # Ultralytics select_device("cpu") sets CUDA_VISIBLE_DEVICES="-1"
    # process-wide during predict; child processes (the volume worker)
    # inherit it and lose the GPU. Restore the previous value afterwards.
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
        enabled, thr = suppress_cross_class, suppress_cross_class_iou
        if enabled is None or thr is None:
            # Import here, AFTER the two predicts — never at module level:
            # pipeline_config touches torch.cuda, and a CUDA-API call before
            # the first YOLO predict segfaults bare (non-Streamlit) processes
            # (measured: R2b/R2c repros); post-predict it is safe (R4).
            import pipeline_config as _pc
            if enabled is None:
                enabled = bool(getattr(_pc, "CROSS_CLASS_SUPPRESS_ENABLED", True))
            if thr is None:
                thr = float(getattr(_pc, "CROSS_CLASS_SUPPRESS_IOU", 0.70))
        if enabled and thr > 0:
            keep_sub, cross_records = _suppress_cross_class_duplicates(
                xyxy[keep], extra[keep, 0], extra[keep, 1], thr)
            keep = keep[keep_sub]
        boxes6 = torch.from_numpy(
            np.concatenate([xyxy[keep], extra[keep]], axis=1).astype(np.float32))
    else:
        boxes6 = torch.zeros((0, 6), dtype=torch.float32)

    orig_bgr = cv2.cvtColor(np.asarray(pil_image), cv2.COLOR_RGB2BGR)
    merged = Results(orig_img=orig_bgr, path=res_s.path, names=res_s.names,
                     boxes=boxes6, speed=res_s.speed)
    merged.suppressed_cross_class = cross_records
    return [merged]


def _box_iou_xyxy(a, b) -> float:
    """IoU between two [x1, y1, x2, y2] bounding boxes."""
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def predict_with_ensemble(model_v10, pil_image, conf, model_v26=None, imgsz=640,
                          iou_match_thr=0.50, add_unmatched_conf=None,
                          suppress_cross_class=None, suppress_cross_class_iou=None):
    """Zero-parameter dual-model detection fusion (YOLOv10b + YOLO26m ONNX).

    Both models are independently trained on VietFood67. Fusion rule:
      1. Run dual-preresize on YOLOv10b and YOLO26m ONNX at the same `conf`.
      2. Greedily match overlapping boxes (IoU >= 0.50): keep YOLOv10b box
         geometry and select the higher-confidence class label (`maxconf`).
      3. Append unmatched YOLO26m ONNX boxes with confidence >= `add_unmatched_conf`
         (defaults to `conf`) to recover missed dishes / 0-box frames.
      4. Apply cross-class duplicate suppression to prevent double-counting.
    """
    res_v10_list = predict_with_dual_preresize(
        model_v10, pil_image, conf, imgsz=imgsz,
        suppress_cross_class=suppress_cross_class,
        suppress_cross_class_iou=suppress_cross_class_iou,
    )
    if model_v26 is None:
        return res_v10_list

    res_v26_list = predict_with_dual_preresize(
        model_v26, pil_image, conf, imgsz=imgsz,
        suppress_cross_class=suppress_cross_class,
        suppress_cross_class_iou=suppress_cross_class_iou,
    )
    r10 = res_v10_list[0]
    r26 = res_v26_list[0]

    def _to_np(res):
        d = res.boxes.data if res.boxes is not None else None
        if d is None or len(d) == 0:
            return np.zeros((0, 6), dtype=np.float32)
        return d.cpu().numpy() if hasattr(d, "cpu") else np.asarray(d, dtype=np.float32)

    d10 = _to_np(r10)
    d26 = _to_np(r26)
    add_thr = float(conf if add_unmatched_conf is None else add_unmatched_conf)

    # Greedy 1-to-1 box matching (IoU >= iou_match_thr)
    pairs = []
    for i in range(len(d10)):
        for j in range(len(d26)):
            iou = _box_iou_xyxy(d10[i, :4], d26[j, :4])
            if iou >= iou_match_thr:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_i, used_j = set(), set()
    match_j_for_i = {}
    for _, i, j in pairs:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            match_j_for_i[i] = j

    fused_rows = []
    for i in range(len(d10)):
        row = d10[i].copy()
        if i in match_j_for_i:
            b = d26[match_j_for_i[i]]
            if b[4] > row[4]:
                row[4] = b[4]
                row[5] = b[5]
        fused_rows.append(row)

    for j in range(len(d26)):
        if j not in used_j and d26[j, 4] >= add_thr:
            fused_rows.append(d26[j].copy())

    cross_records = list(getattr(r10, "suppressed_cross_class", []) or [])
    if fused_rows:
        arr = np.stack(fused_rows, axis=0).astype(np.float32)
        enabled, thr = suppress_cross_class, suppress_cross_class_iou
        if enabled is None or thr is None:
            import pipeline_config as _pc
            if enabled is None:
                enabled = bool(getattr(_pc, "CROSS_CLASS_SUPPRESS_ENABLED", True))
            if thr is None:
                thr = float(getattr(_pc, "CROSS_CLASS_SUPPRESS_IOU", 0.70))
        if enabled and thr > 0 and len(arr) > 1:
            keep_sub, extra_cross = _suppress_cross_class_duplicates(
                arr[:, :4], arr[:, 4], arr[:, 5], thr)
            arr = arr[keep_sub]
            cross_records.extend(extra_cross)
        boxes6 = torch.from_numpy(arr)
    else:
        boxes6 = torch.zeros((0, 6), dtype=torch.float32)

    merged = Results(orig_img=r10.orig_img, path=r10.path, names=r10.names,
                     boxes=boxes6, speed=r10.speed)
    merged.suppressed_cross_class = cross_records
    return [merged]


def _run_detector_for_image(model, pil_image, conf):
    """Dispatch to dual-model Ensemble when enabled in session_state, else YOLOv10b."""
    if st.session_state.get("use_yolo_ensemble", False):
        model_v26 = load_yolo26_onnx_model()
        if model_v26 is not None:
            return predict_with_ensemble(model, pil_image, conf, model_v26=model_v26)
    return predict_with_dual_preresize(model, pil_image, conf)


def detect_multi_view_images(conf, uploaded_files, model):
    """Multi-View Median Fusion across 2-5 photos of the same meal (zero parameters).

    Runs the exact single-image detection + volume pipeline on each view, then
    aggregates meal mass and per-dish consensus masses via median across views
    to suppress viewpoint depth variance and single-view detection outliers.
    """
    if not uploaded_files or len(uploaded_files) < 2:
        st.info("📐 Hãy tải lên ít nhất **2 ảnh** (khuyến nghị **3 góc chụp khác nhau**) của cùng một bữa ăn có đặt marker ArUco 30 mm.")
        return

    # Preview thumbnails
    st.markdown(f"**🖼️ Đã tải lên {len(uploaded_files)} góc chụp:**")
    prev_cols = st.columns(min(len(uploaded_files), 5), gap="small")
    upright_imgs = []
    for idx, uf in enumerate(uploaded_files):
        img = ImageOps.exif_transpose(Image.open(uf))
        upright_imgs.append((getattr(uf, "name", f"view_{idx+1}.jpg"), img))
        with prev_cols[idx % len(prev_cols)]:
            st.image(img, caption=f"Góc {idx + 1}", width="stretch")

    run_btn = st.button("🔍 Phân tích đa góc chụp (Multi-View Median)", type="primary", width="stretch")
    if not run_btn:
        return

    import volume_integration
    import pipeline_config as _pc

    seg_backend = st.session_state.get(
        "seg_backend", getattr(_pc, "SEGMENTATION_BACKEND", "mobilesam")
    )
    use_ensemble = bool(st.session_state.get("use_yolo_ensemble", False))
    det_label = "Ensemble (YOLOv10b + YOLO26m ONNX)" if use_ensemble else "YOLOv10b"

    view_records = []
    progress_bar = st.progress(0, text="Đang phân tích từng góc chụp...")
    t_all_start = time.time()

    for idx, (fname, pil_img) in enumerate(upright_imgs):
        progress_bar.progress(
            idx / float(len(upright_imgs)),
            text=f"Đang xử lý Góc {idx + 1}/{len(upright_imgs)} ({fname})...",
        )
        vol_src = pil_img.copy()
        vol_src.thumbnail((2000, 2000))
        bbox_scale = (
            float(vol_src.width) / float(pil_img.width),
            float(vol_src.height) / float(pil_img.height),
        )

        t0 = time.time()
        detected = _run_detector_for_image(model, pil_img, conf)
        t_det = time.time() - t0

        boxes = detected[0].boxes
        annot_bgr = detected[0].plot()[:, :, ::-1]

        volume_result = None
        volume_estimations = []
        suppressed_dishes = []
        effective_scale = None
        t_vol = 0.0
        if boxes is not None and len(boxes) > 0 and volume_integration.volume_pipeline_available(seg_backend):
            t1 = time.time()
            try:
                v_dets = volume_integration.extract_yolo_detections(
                    detected, class_names, bbox_scale=bbox_scale, min_confidence=0.0
                )
                volume_result = volume_integration.estimate_nutrition_volume(
                    vol_src, v_dets, fname, backend=seg_backend
                )
            except Exception as e:
                print(f"[MultiView] Volume error on view {idx + 1}: {e}")
                volume_result = None
            t_vol = time.time() - t1
            if volume_result is not None:
                effective_scale, volume_estimations, suppressed_dishes = _resolve_ui_scale_mode(volume_result)

        # Build per-view raw entries (reusing exact containment absorption)
        sx, sy = bbox_scale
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
                bx = b.xyxy[0].cpu().numpy().tolist() if hasattr(b.xyxy[0], "cpu") else list(b.xyxy[0])
                sbx = [bx[0] * sx, bx[1] * sy, bx[2] * sx, bx[3] * sy]
                if _match_suppressed_dish(suppressed_dishes, sbx) is not None:
                    continue
                vol_est = _find_volume_estimation(volume_estimations, sbx)
                if vol_est is not None:
                    mass_g = float(vol_est.mass_g)
                    vol_cm3 = float(vol_est.volume_cm3)
                    nutr = dict(vol_est.nutrition)
                    has_vol = True
                else:
                    ref_n = class_names[cid].get("nutrition") or {}
                    mass_g = float(class_names[cid].get("serving_size_g", 0.0) or 0.0)
                    vol_cm3 = None
                    nutr = dict(ref_n)
                    has_vol = False
                raw_entries.append({
                    "class_id": cid,
                    "class_name": cname,
                    "conf": c_conf,
                    "bbox": sbx,
                    "has_volume": has_vol,
                    "mass_g": mass_g,
                    "volume_cm3": vol_cm3,
                    "nutrition": nutr,
                })

        active_entries = _absorb_contained_ingredients(raw_entries)
        per_class_mass = {}
        per_class_vol = {}
        per_class_conf = {}
        view_nutr = _new_total_nutrition()
        view_total_mass = 0.0
        for e in active_entries:
            cn = e["class_name"]
            per_class_mass[cn] = per_class_mass.get(cn, 0.0) + float(e["mass_g"] or 0.0)
            if e["has_volume"] and e["volume_cm3"] is not None:
                per_class_vol[cn] = per_class_vol.get(cn, 0.0) + float(e["volume_cm3"])
            per_class_conf[cn] = max(per_class_conf.get(cn, 0), int(e["conf"]))
            view_total_mass += float(e["mass_g"] or 0.0)
            for k in view_nutr:
                if e["nutrition"].get(k) is not None:
                    view_nutr[k] += float(e["nutrition"][k])

        view_records.append({
            "view_idx": idx + 1,
            "file_name": fname,
            "annotated_rgb": annot_bgr,
            "scale_source": effective_scale or "reference_serving_fallback",
            "total_mass_g": round(view_total_mass, 1),
            "total_calories": round(view_nutr["Calories"], 1),
            "per_class_mass": per_class_mass,
            "per_class_vol": per_class_vol,
            "per_class_conf": per_class_conf,
            "nutrition": {k: round(v, 2) for k, v in view_nutr.items()},
            "n_dishes": len(active_entries),
            "time_s": round(t_det + t_vol, 2),
        })

    progress_bar.progress(1.0, text=f"Hoàn tất phân tích {len(upright_imgs)} góc chụp!")
    total_elapsed_s = round(time.time() - t_all_start, 2)

    # ── Zero-Parameter Multi-View Median Aggregation ──
    n_views = len(view_records)
    # 1. Meal-level total mass median across all views (matches evaluated E2E multi-view median)
    view_masses = [vr["total_mass_g"] for vr in view_records]
    median_meal_mass = float(np.median(view_masses))
    spread_meal_mass = float(np.max(view_masses) - np.min(view_masses)) if len(view_masses) > 1 else 0.0
    cv_meal_pct = (
        (float(np.std(view_masses)) / float(np.mean(view_masses)) * 100.0)
        if np.mean(view_masses) > 0 else 0.0
    )

    # 2. Per-dish consensus (majority vote >= ceil(N/2) views to reject single-view FP outliers)
    class_lookup = {c["name"]: c for c in class_names}
    appearances = {}
    for vr in view_records:
        for cn, mg in vr["per_class_mass"].items():
            appearances.setdefault(cn, []).append((mg, vr["per_class_vol"].get(cn), vr["per_class_conf"].get(cn, 0)))

    min_votes = max(1, (n_views + 1) // 2)
    consensus_classes = [cn for cn, vals in appearances.items() if len(vals) >= min_votes]
    rejected_outliers = [cn for cn, vals in appearances.items() if len(vals) < min_votes]
    if not consensus_classes and appearances:
        consensus_classes = list(appearances.keys())
        rejected_outliers = []

    consensus_items = []
    total_nutrition = _new_total_nutrition()
    # Include micronutrients for rule engine facts JSON
    full_12_nutrients = {
        "Calories": 0.0, "Protein": 0.0, "Fat": 0.0, "Carbs": 0.0,
        "Saturates": 0.0, "Sugar": 0.0, "Salt": 0.0, "Sodium": 0.0,
        "Calcium": 0.0, "Iron": 0.0, "Zinc": 0.0, "Cholesterol": 0.0,
    }

    for cn in consensus_classes:
        vals = appearances[cn]
        med_mass = round(float(np.median([v[0] for v in vals])), 1)
        vols = [v[1] for v in vals if v[1] is not None]
        med_vol = round(float(np.median(vols)), 1) if vols else None
        avg_conf = int(round(float(np.mean([v[2] for v in vals]))))
        c_info = class_lookup.get(cn, {})
        n_100 = c_info.get("nutrition_per_100g") or {}
        if n_100 and med_mass > 0:
            item_nutr = {k: round(float(v) * (med_mass / 100.0), 2) for k, v in n_100.items()}
        else:
            item_nutr = dict(c_info.get("nutrition") or {})
        for k in total_nutrition:
            total_nutrition[k] += float(item_nutr.get(k, 0.0) or 0.0)
        for k in full_12_nutrients:
            full_12_nutrients[k] += float(item_nutr.get(k, 0.0) or 0.0)
        consensus_items.append({
            "name": cn,
            "votes": f"{len(vals)}/{n_views} góc",
            "conf": avg_conf,
            "mass_g": med_mass,
            "volume_cm3": med_vol,
            "nutrition": item_nutr,
        })

    total_nutrition = {k: round(v, 2) for k, v in total_nutrition.items()}
    full_12_nutrients = {k: round(v, 2) for k, v in full_12_nutrients.items()}

    # ── Render Results ──
    st.success(
        f"✅ Hoàn tất **Multi-View Median ({n_views} góc chụp)** · Bộ phát hiện: **{det_label}** · "
        f"Tổng thời gian: **{total_elapsed_s:.1f}s**"
    )

    # Annotated per-view gallery
    st.markdown('<div class="section-title">📸 Ảnh nhận diện theo từng góc chụp</div>', unsafe_allow_html=True)
    gal_cols = st.columns(min(n_views, 4), gap="small")
    for idx, vr in enumerate(view_records):
        with gal_cols[idx % len(gal_cols)]:
            st.image(
                vr["annotated_rgb"],
                caption=f"Góc {vr['view_idx']}: {vr['total_mass_g']:.0f} g · {vr['total_calories']:.0f} kcal ({vr['scale_source']})",
                width="stretch",
            )

    # Summary KPIs
    st.markdown(ui.divider_dot("Kết quả tổng hợp đa góc chụp (Trung vị — 0 tham số)"), unsafe_allow_html=True)
    st.markdown(ui.kpi_row([
        ui.kpi_card("Tổng khối lượng (Trung vị)", f"{median_meal_mass:.1f}", unit="g",
                    sub=f"Dao động {spread_meal_mass:.0f} g · CV {cv_meal_pct:.1f}%", icon="⚖️", accent="amber"),
        ui.kpi_card("Tổng năng lượng", f"{total_nutrition['Calories']:.1f}", unit="kcal",
                    sub=f"Từ {len(consensus_items)} món đồng thuận", icon="🔥", accent="red"),
        ui.kpi_card("Số góc hợp nhất", f"{n_views}", unit="góc",
                    sub=f"Lọc {len(rejected_outliers)} nhiễu đơn góc", icon="📐", accent="teal"),
    ]), unsafe_allow_html=True)
    st.markdown(_totals_kpi_row(total_nutrition), unsafe_allow_html=True)

    # Consensus dish table
    if consensus_items:
        st.markdown('<div class="section-title">🍽️ Chi tiết từng món (Trung vị đa góc)</div>', unsafe_allow_html=True)
        df_cons = pd.DataFrame([
            {
                "Món ăn": it["name"],
                "Xuất hiện": it["votes"],
                "Tin cậy TB (%)": it["conf"],
                "Khối lượng trung vị (g)": it["mass_g"],
                "Thể tích trung vị (cm³)": it["volume_cm3"] if it["volume_cm3"] is not None else "Cần ArUco",
                "Calo (kcal)": it["nutrition"].get("Calories", 0),
                "Protein (g)": it["nutrition"].get("Protein", 0),
                "Carb (g)": it["nutrition"].get("Carbs", 0),
                "Chất béo (g)": it["nutrition"].get("Fat", 0),
                "Muối (g)": it["nutrition"].get("Salt", 0),
            }
            for it in consensus_items
        ])
        st.dataframe(df_cons, width="stretch", hide_index=True)

    if rejected_outliers:
        st.caption(f"🛡️ Bộ lọc đa số (≥ {min_votes}/{n_views} góc) đã loại bỏ phát hiện đơn góc có khả năng nhiễu: {', '.join(rejected_outliers)}.")

    # Per-view breakdown table
    with st.expander("📊 Đối chiếu chi tiết từng góc chụp"):
        df_views = pd.DataFrame([
            {
                "Góc chụp": f"Góc {vr['view_idx']} ({vr['file_name']})",
                "Nguồn tỷ lệ": vr["scale_source"],
                "Số món": vr["n_dishes"],
                "Tổng khối lượng (g)": vr["total_mass_g"],
                "Tổng Calo (kcal)": vr["total_calories"],
                "Thời gian (s)": vr["time_s"],
            }
            for vr in view_records
        ])
        st.dataframe(df_views, width="stretch", hide_index=True)

    # Export JSON
    mv_payload = {
        "mode": "multi_view_median",
        "detector": det_label,
        "seg_backend": seg_backend,
        "n_views": n_views,
        "median_meal_mass_g": round(median_meal_mass, 1),
        "view_cv_pct": round(cv_meal_pct, 2),
        "consensus_items": consensus_items,
        "rejected_single_view_outliers": rejected_outliers,
        "total_nutrition": full_12_nutrients,
        "per_view_summary": [
            {k: v for k, v in vr.items() if k != "annotated_rgb"} for vr in view_records
        ],
    }
    st.download_button(
        label="🧾 Tải báo cáo Multi-View (JSON)",
        data=json.dumps(mv_payload, ensure_ascii=False, indent=2).encode("utf-8"),
        mime="application/json",
        file_name=f"multiview_{datetime.datetime.now().strftime('%d-%m-%Y_%H%M')}.json",
        width="stretch",
    )

    st.divider()
    count_dict_names = {it["name"]: 1 for it in consensus_items}
    st.session_state.last_detected_dishes = count_dict_names
    st.session_state.last_total_nutrition = full_12_nutrients
    st.session_state.last_nutrition_items = [
        {"name": it["name"], "mass": it["mass_g"], "nutrition": it["nutrition"]}
        for it in consensus_items
    ]
    st.info("💡 Đã lưu bữa ăn vừa quét — chuyển sang tab **💬 Tư vấn dinh dưỡng** để xem nhận xét và gợi ý các món ăn tiếp theo.")


def detect_image(conf, uploaded_file, model, url=False):
        if "button_clicked" not in st.session_state:
            st.session_state.button_clicked = False
        
        if "is_reset" not in st.session_state:
            st.session_state.is_reset = False
        
        if "show_image" not in st.session_state:
            st.session_state.show_image = True

        reset_button = None
        predict_button = None
        
        def toggle_button(reset = False):
            st.session_state.button_clicked = not st.session_state.button_clicked
            st.session_state.show_image = not st.session_state.show_image
            if reset == True:
                st.session_state.is_reset = not st.session_state.is_reset
        
        original_image = st.empty()

        if url==False:
            uploaded_image = Image.open(uploaded_file)
        else:
            response = requests.get(uploaded_file)
            response.raise_for_status()
            uploaded_image = Image.open(BytesIO(response.content))

        # Apply EXIF orientation ONCE here so display, YOLO and the volume
        # pipeline all share the same upright frame. Photos with orientation=6
        # (90° rotated) previously diverged: YOLO boxes were mapped onto a
        # transposed volume source — rotated overlays, wrong masks, tiny kcal.
        uploaded_image = ImageOps.exif_transpose(uploaded_image)

        # Volume pipeline source: aspect-preserving. Capped at 2000px for pipeline speed.
        # (EXIF orientation was already applied to uploaded_image above.)
        volume_source_image = uploaded_image.copy()
        volume_source_image.thumbnail((2000, 2000))

        # Consistent coordinate transform: rescale YOLO boxes from original image space
        # (W_orig, H_orig) to volume_source_image space (W_vol, H_vol)
        bbox_scale = (
            float(volume_source_image.width) / float(uploaded_image.width),
            float(volume_source_image.height) / float(uploaded_image.height),
        )

        if st.session_state.show_image and not st.session_state.is_reset and not st.session_state.button_clicked:   
            original_image = st.image(volume_source_image, output_format="JPEG", width="stretch")

        if not st.session_state.is_reset:
            col1, col2 = st.columns([0.8, 0.2], gap="large")
            with col1:
                if st.session_state.show_image and not st.session_state.button_clicked and not original_image == st.empty():
                    st.markdown("**🖼️ Ảnh gốc**")
                elif not st.session_state.show_image and st.session_state.button_clicked:
                    st.markdown("**📸 Ảnh dự đoán**")
            with col2:
                if not st.session_state.button_clicked:
                    predict_button = st.button("🔍 Dự đoán", width="stretch", type="primary", on_click=toggle_button)
                else:
                    reset_button = st.button("🔄 Đặt lại", width="stretch", type="primary", on_click=toggle_button, args=[True])
                    uploaded_file = None
        if st.session_state.show_image and st.session_state.is_reset and not st.session_state.button_clicked:
            st.session_state.is_reset = False

        if st.session_state.button_clicked and not reset_button:
            with st.spinner("Đang phân tích món ăn..."):
                t_yolo_start = time.time()
                detected_image = _run_detector_for_image(model, uploaded_image, conf)
                yolo_time_s = time.time() - t_yolo_start
                image_path = getattr(uploaded_file, "name", None) if not isinstance(uploaded_file, str) else None
                detect_image_result(detected_image, model,
                                    source_image=volume_source_image,
                                    image_path=image_path,
                                    bbox_scale=bbox_scale,
                                    yolo_time_s=yolo_time_s)

def detect_camera(conf, model, address):
    vid_cap = cv2.VideoCapture('rtsp://admin:' + address)
    vid_cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    vid_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 640)
    vid_cap.set(cv2.CAP_PROP_FPS, 15)
    fps = vid_cap.get(cv2.CAP_PROP_FPS)

    while True:
        if vid_cap.isOpened():
            st.toast("Đã kết nối camera", icon="✅")
            break
        else:
            vid_cap.release()
            return
    try:
        st_frame = st.empty()

        items = {}
        total_nutrition = _new_total_nutrition()

        totals_placeholder = st.empty()
        results_placeholder = st.empty()
        st.markdown('<div class="section-title">🍽️ Kết quả nhận diện</div>'
                    '<div class="section-sub">Các món ăn được phát hiện từ IP camera '
                    '(cập nhật trực tiếp).</div>', unsafe_allow_html=True)

        frame_count = 0
        start_time = time.time()
        while True:
            success, image = vid_cap.read()
            if success:
                results = model.track(source=image, conf=conf, imgsz=640, save=False, device="cpu", stream=True, half=False)

                for r in results:
                    im_bgr = r.plot()
                    frame_count += 1
                    elapsed_time = time.time() - start_time
                    if elapsed_time >= 1.0:
                        fps = frame_count / elapsed_time
                        start_time = time.time()
                        frame_count = 0
                    cv2.putText(im_bgr, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    im_rgb = Image.fromarray(im_bgr[..., ::-1])
                    st_frame.image(im_rgb, caption='Camera IP', width="stretch")

                    for pred in r.boxes:
                        class_id = int(pred.cls[0].item())
                        class_name = class_names[int(class_id)]["name"]
                        confident = int(round(pred.conf[0].item(), 2)*100)
                        serving = class_names[int(class_id)]["serving_type"]

                        if isinstance(pred.xyxy, torch.Tensor):
                            boxes = pred.xyxy.cpu().numpy()
                        else:
                            boxes = pred.xyxy.numpy()

                        image_np = r.orig_img

                        bounding_box_images = extract_bounding_box_image(image_np, boxes)

                        bbox_image_html = ""
                        if bounding_box_images:
                            bbox_image = bounding_box_images[0]
                            bbox_image_pil = Image.fromarray(cv2.cvtColor(bbox_image, cv2.COLOR_BGR2RGB))

                            buffered = io.BytesIO()
                            bbox_image_pil.save(buffered, format="JPEG")
                            img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                            bbox_image_html = ui.thumb_img(img_str)

                        if class_name not in items:
                            card_html, nutrition = _dish_card_for_detection(
                                class_id, class_name, confident, serving, bbox_image_html)
                            if card_html is not None:
                                items[class_name] = card_html
                                if nutrition:
                                    for key in total_nutrition:
                                        if key in nutrition:
                                            total_nutrition[key] += nutrition[key]

                totals_placeholder.markdown(_totals_kpi_row(total_nutrition), unsafe_allow_html=True)
                if items:
                    cards = "".join(items.values())
                    results_placeholder.markdown(
                        f'<div class="result-panel">{cards}</div>', unsafe_allow_html=True)

                st.session_state.last_detected_dishes = {name: 1 for name in items}
                st.session_state.last_total_nutrition = total_nutrition
            else:
                break
    except Exception as e:
        st.error(f"Lỗi tải video: {str(e)}")
    finally:
        vid_cap.release()

from typing import List, NamedTuple
result_queue = queue.Queue(maxsize=12)

class Detection(NamedTuple):
    class_id: int
    class_name: str
    confident: float
    serving: str
    bbox_image_html: str

class VideoTransformer(VideoTransformerBase):
    def __init__(self, conf, model):
        self.conf = conf
        self.model = model
        self.prev_time = time.time()
        self.frame_count = 0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        mirrored_frame = cv2.flip(img, 1)
        results = self.model(source=mirrored_frame, conf=self.conf, imgsz=640, save=False, device="cpu", stream=True, vid_stride=80, half=False)
        # results = self.model.track(source=mirrored_frame, conf=self.conf, imgsz=640, save=False, device="cpu", stream=True)
        detections = []
        for r in results:
            im_bgr = r.plot()
            for pred in r.boxes:
                class_id = int(pred.cls[0].item())
                if isinstance(pred.xyxy, torch.Tensor):
                    boxes = pred.xyxy.cpu().numpy()
                else:
                    boxes = pred.xyxy.numpy()
            
                image_np = r.orig_img 
                
                bounding_box_images = extract_bounding_box_image(image_np, boxes)

                bbox_image_html = ""
                if bounding_box_images:
                    bbox_image = bounding_box_images[0]
                    bbox_image_pil = Image.fromarray(cv2.cvtColor(bbox_image, cv2.COLOR_BGR2RGB))

                    buffered = io.BytesIO()
                    bbox_image_pil.save(buffered, format="JPEG")
                    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                    bbox_image_html = ui.thumb_img(img_str)
                detections.append(
                    Detection(
                        class_id = int(pred.cls[0].item()),
                        class_name = class_names[int(class_id)]["name"],
                        confident = int(round(pred.conf[0].item(), 2)*100),
                        serving = class_names[int(class_id)]["serving_type"],
                        bbox_image_html = bbox_image_html
                    )
                )

        im_rgb = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB)
        
        self.frame_count += 1
        current_time = time.time()
        elapsed_time = current_time - self.prev_time

        if elapsed_time >= 1.0:
            fps = self.frame_count / elapsed_time
            self.prev_time = current_time
            self.frame_count = 0
        else:
            fps = self.frame_count / elapsed_time
  

        cv2.putText(im_rgb, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        if not result_queue.full():
            result_queue.put(detections)

        return av.VideoFrame.from_ndarray(im_rgb, format="rgb24")   



def detect_webcam(conf, model):
    webrtc_ctx = webrtc_streamer(
        key="webcam_1",
        mode=WebRtcMode.SENDRECV,
        video_transformer_factory=lambda: VideoTransformer(conf, model),
        rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if webrtc_ctx.state.playing:
        totals_placeholder = st.empty()
        results_placeholder = st.empty()
        st.markdown('<div class="section-title">🍽️ Kết quả nhận diện</div>'
                    '<div class="section-sub">Các món ăn được phát hiện từ webcam '
                    '(cập nhật trực tiếp).</div>', unsafe_allow_html=True)

        items = {}
        total_nutrition = _new_total_nutrition()

        while True:
            detections = result_queue.get()

            for detection in detections:
                class_id = detection.class_id
                class_name = detection.class_name
                confident = detection.confident
                serving = detection.serving
                bbox_image_html = detection.bbox_image_html

                if class_name not in items:
                    card_html, nutrition = _dish_card_for_detection(
                        class_id, class_name, confident, serving, bbox_image_html)
                    if card_html is not None:
                        items[class_name] = card_html
                        if nutrition:
                            for key in total_nutrition:
                                if key in nutrition:
                                    total_nutrition[key] += nutrition[key]

            totals_placeholder.markdown(_totals_kpi_row(total_nutrition), unsafe_allow_html=True)
            if items:
                cards = "".join(items.values())
                results_placeholder.markdown(
                    f'<div class="result-panel">{cards}</div>', unsafe_allow_html=True)

            st.session_state.last_detected_dishes = {name: 1 for name in items}
            st.session_state.last_total_nutrition = total_nutrition

    result_queue.queue.clear()


import onnxruntime as ort

model_path = "./model/yolov26/best.onnx"


@st.cache_resource
def load_onnx_model():
    session = ort.InferenceSession(model_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return session, input_name, output_name

def preprocess(image):
    img = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (640, 640))
    img = img.astype(np.float32) / 255.0

    img = img.astype(np.float16)


    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)
    return img



def postprocess(outputs, frame, original_size, conf, model):
    h, w, _ = original_size
    for output_array in outputs:
        for output in output_array[0]:
            x1, y1, x2, y2, score, class_id = output[:6]
            if score > conf: 
                x1, y1, x2, y2 = x1 * w / 640, y1 * h / 640, x2 * w / 640, y2 * h / 640
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                if class_id < len(class_names):
                    class_name = class_names[int(class_id)]["name"]
                label = f"{class_name}: {score:.2f}"

                font_scale = 1.0  
                thickness = 3     
                
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 255, 0), thickness)
        return frame

def detect_video(conf, uploaded_file, model):
    if uploaded_file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_input_file:
            temp_input_file.write(uploaded_file.read())
            temp_input_file_path = temp_input_file.name
        detect_from_file(conf=conf, video_file=temp_input_file_path, model=model)

def detect_from_file(conf, video_file, model):
    if video_file:
        cap = cv2.VideoCapture(video_file)

    current_time = datetime.datetime.now()
    timestamp = current_time.strftime("%d-%m-%Y")

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 25.0

    with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4', dir=tempfile.gettempdir()) as mp4_file:
        mp4_filename = mp4_file.name
        out = cv2.VideoWriter(mp4_filename, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

    st_frame = st.empty()

    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        rewind_button = st.button("⏪ Lùi 10 giây", width="stretch")
    with col2:
        stop_button = st.button("⏹ Dừng", width="stretch")
        stop_pressed = False
    with col3:
        fast_forward_button = st.button("⏩ Tới 10 giây", width="stretch")

    frame_count = 0
    start_time = time.time()

    stop_pressed = False
    skip_frames = 0

    totals_placeholder = st.empty()
    results_placeholder = st.empty()
    st.markdown('<div class="section-title">🍽️ Kết quả nhận diện</div>'
                '<div class="section-sub">Các món ăn được phát hiện trong video '
                '(cập nhật trực tiếp).</div>', unsafe_allow_html=True)

    items = {}
    nutrition_data = []
    total_nutrition = _new_total_nutrition()

    while True:
        success, image = cap.read()

        if skip_frames > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, cap.get(cv2.CAP_PROP_POS_FRAMES) + skip_frames)
            skip_frames = 0
        if rewind_button:
            skip_frames = -int(fps * 10)
        if fast_forward_button:
            skip_frames = int(fps * 10)
        if stop_button:
            stop_pressed = True

        if not success or stop_pressed:
            break

        results = model.predict(source=image, conf=conf, imgsz=640, save=False, device="cpu", half=False)

        for r in results:
            im_bgr = r.plot()
            frame_count += 1
            elapsed_time = time.time() - start_time
            if elapsed_time >= 1.0:
                fps = frame_count / elapsed_time
                start_time = time.time()
                frame_count = 0
            cv2.putText(im_bgr, f"FPS: {fps:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            out.write(im_bgr)

            im_rgb = Image.fromarray(im_bgr[..., ::-1])
            st_frame.image(im_rgb, caption='Video dự đoán', width="stretch")

            for pred in r.boxes:
                class_id = int(pred.cls[0].item())
                class_name = class_names[int(class_id)]["name"]
                confident = int(round(pred.conf[0].item(), 2)*100)
                serving = class_names[int(class_id)]["serving_type"]

                if isinstance(pred.xyxy, torch.Tensor):
                    boxes = pred.xyxy.cpu().numpy()
                else:
                    boxes = pred.xyxy.numpy()

                image_np = r.orig_img

                bounding_box_images = extract_bounding_box_image(image_np, boxes)

                bbox_image_html = ""
                if bounding_box_images:
                    bbox_image = bounding_box_images[0]
                    bbox_image_pil = Image.fromarray(cv2.cvtColor(bbox_image, cv2.COLOR_BGR2RGB))

                    buffered = io.BytesIO()
                    bbox_image_pil.save(buffered, format="JPEG")
                    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
                    bbox_image_html = ui.thumb_img(img_str)

                if class_name not in items:
                    card_html, nutrition = _dish_card_for_detection(
                        class_id, class_name, confident, serving, bbox_image_html)
                    if card_html is not None:
                        items[class_name] = card_html
                        if nutrition:
                            for key in total_nutrition:
                                if key in nutrition:
                                    total_nutrition[key] += nutrition[key]
                            nutrition_data.append({
                                "name": class_name,
                                "serving": ui.vi_serving(serving),
                                "conf": confident,
                                "nutrition": {k: nutrition.get(k) for k in _NUTRIENT_ORDER},
                            })

        totals_placeholder.markdown(_totals_kpi_row(total_nutrition), unsafe_allow_html=True)
        if items:
            cards = "".join(items.values())
            results_placeholder.markdown(
                f'<div class="result-panel">{cards}</div>', unsafe_allow_html=True)

        if stop_button:
            stop_pressed = True
            stop_button = None
            break

    cap.release()
    out.release()
    st.session_state.last_detected_dishes = {name: 1 for name in items}
    st.session_state.last_total_nutrition = total_nutrition

    with tempfile.NamedTemporaryFile(delete=False, suffix='.csv', dir=tempfile.gettempdir()) as csv_file:
        csv_filename = csv_file.name
    with open(csv_filename, mode='w', newline='', encoding='utf-8-sig') as file:
        writer = csv.writer(file)
        writer.writerow(["Tên món", "Khẩu phần", "Tin cậy (%)", "Calo (kcal)", "Protein (g)",
                         "Carb (g)", "Chất béo (g)", "Bão hòa (g)", "Đường (g)", "Muối (g)"])
        for d in nutrition_data:
            n = d["nutrition"]
            writer.writerow([d["name"], d["serving"], d["conf"],
                             n["Calories"], n["Protein"], n["Carbs"], n["Fat"],
                             n["Saturates"], n["Sugar"], n["Salt"]])
    with open(csv_filename, "rb") as file:
        the_csv = file.read()

    # Đọc video đã xử lý SAU khi ghi xong (trước đây bị đọc trước → file tải về rỗng)
    with open(mp4_filename, "rb") as file:
        the_mp4 = file.read()

    col1, col2 = st.columns(2, gap="large")
    with col1:
        download_video = st.download_button(label="🎬 Video đã xử lý (MP4)",
                                data=the_mp4,
                                mime="video/mp4",
                                file_name=f"{timestamp}.mp4",
                                width="stretch",
                                key=f"download_video_button_{timestamp}")
        if download_video:
            os.remove(mp4_filename)
    with col2:
        download_csv = st.download_button(label="📊 Kết quả dự đoán (CSV)",
                            data=the_csv,
                            file_name=f"{timestamp}.csv",
                            width="stretch",
                            key=f"download_csv_video_button_{timestamp}")
        if download_csv:
            os.remove(csv_filename)
