import streamlit as st
import warnings
import logging
import os
# google.generativeai is deprecated in favor of google.genai; the advisory flow
# still uses the old SDK, so silence its startup FutureWarning until migrated.
warnings.filterwarnings(
    "ignore",
    message=r"\s*All support for the `google\.generativeai` package has ended",
    category=FutureWarning,
)
# Make the volume/segmentation pipeline observable in the Streamlit console
# (backend actually used, FoodSAM fallbacks, worker failures).
for _name in ("volume_integration", "food_volume_pipeline", "foodsam_segmenter",
              "food_segmentation", "scale_recovery", "depth_estimation"):
    _lg = logging.getLogger(_name)
    _lg.setLevel(logging.INFO)
    if not _lg.handlers:
        _h = logging.StreamHandler()
        _h.setFormatter(logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        _lg.addHandler(_h)
try:
    import google.generativeai as genai
except ImportError:
    genai = None
import datetime
import json
import re
import time
from pathlib import Path

from utils import (
    detect_image, detect_multi_view_images,
    load_model, calculate_bmi, calculate_tdee_mifflin_st_jeor,
    build_structured_facts, retrieve_context, get_secret, resolve_llm_backend
)
import ui_components as ui
from report_pdf import generate_health_profile_pdf

st.set_page_config(
    page_title="FoodDetector — Nhận diện & Phân tích Dinh dưỡng",
    page_icon="🍜",
    layout="wide",
)

GOAL_VI = {"lose": "Giảm cân", "maintain": "Giữ cân", "gain": "Tăng cân"}
SEX_VI = {"male": "Nam", "female": "Nữ"}
ACTIVITY_VI = {
    1.2: "Ít vận động (sedentary)",
    1.375: "Vận động nhẹ (lightly active)",
    1.55: "Vận động vừa (moderately active)",
    1.725: "Vận động nhiều (very active)",
    1.9: "Vận động nặng (extra active)",
}

DEFAULT_PROFILE = {
    "full_name": "",
    "age": 25,
    "sex": "female",
    "weight": 65.0,
    "height": 170.0,
    "activity_factor": 1.2,
    "goal": "maintain",
    "note": "",
}


@st.cache_resource(show_spinner=False)
def _warmup_runtime() -> bool:
    """Nạp sẵn mô hình nhận diện YOLO và khởi động nền worker 3D ngay khi mở app."""
    try:
        load_model()
    except Exception:
        pass
    try:
        import volume_integration as _vi
        _vi.prewarm_volume_daemon()
    except Exception:
        pass
    return True


def compute_rda(profile: dict, tdee: float) -> dict:
    """RDA mục tiêu hằng ngày từ TDEE và mục tiêu sức khỏe."""
    goal = profile["goal"]
    if goal == "lose":
        calories_target = tdee - 500
    elif goal == "gain":
        calories_target = tdee + 500
    else:
        calories_target = tdee
    return {
        "Calories": max(1200.0, calories_target),
        "Protein": profile["weight"] * 1.6,
        "Fat": (calories_target * 0.25) / 9.0,
        "Saturates": (calories_target * 0.08) / 9.0,
        "Sugar": 50.0,
        "Salt": 6.0,
    }


# Initialize default user profile and RDA
if "user_profile" not in st.session_state:
    st.session_state.user_profile = dict(DEFAULT_PROFILE)

if "user_rda" not in st.session_state:
    w = st.session_state.user_profile["weight"]
    h = st.session_state.user_profile["height"]
    tdee = calculate_tdee_mifflin_st_jeor(
        w, h, st.session_state.user_profile["age"],
        st.session_state.user_profile["sex"], st.session_state.user_profile["activity_factor"])
    st.session_state.user_rda = compute_rda(st.session_state.user_profile, tdee)


# ═════════════════════════════════════════════════════════════════════
# SIDEBAR — thương hiệu + tóm tắt thể trạng
# ═════════════════════════════════════════════════════════════════════
def render_sidebar():
    resolve_llm_backend()
    with st.sidebar:
        st.markdown(f"""
        <div class="sidebar-brand">
            <span class="brand-badge">🍜</span>
            <div class="sidebar-brand-name">FoodDetector
                <small>Nhận diện món Việt · Đo lường dinh dưỡng</small>
            </div>
        </div>
        """, unsafe_allow_html=True)

        profile = st.session_state.user_profile
        bmi = calculate_bmi(profile["weight"], profile["height"])
        tdee = calculate_tdee_mifflin_st_jeor(
            profile["weight"], profile["height"], profile["age"],
            profile["sex"], profile["activity_factor"])
        rda = st.session_state.user_rda

        full_name_str = str(profile.get("full_name", "") or "").strip()
        name_line = (
            f'<div style="font-size:12px; font-weight:700; color: var(--amber); margin-bottom:2px;">👤 {full_name_str}</div>'
            if full_name_str else ""
        )

        st.markdown(f"""
        <div class="sidebar-stat-row">
            <div class="sidebar-stat"><span class="v">{bmi:.1f}</span><span class="l">BMI</span></div>
            <div class="sidebar-stat"><span class="v">{tdee:.0f}</span><span class="l">TDEE (kcal)</span></div>
            <div class="sidebar-stat"><span class="v">{rda['Calories']:.0f}</span><span class="l">Mục tiêu</span></div>
        </div>
        {name_line}
        <div style="font-size:11px; color: var(--text-faint); margin-bottom: 0.4rem;">
            {SEX_VI.get(profile['sex'], profile['sex'])} · {profile['age']} tuổi ·
            {profile['weight']:.0f} kg · {profile['height']:.0f} cm · {GOAL_VI.get(profile['goal'], '')}
        </div>
        """, unsafe_allow_html=True)

        st.divider()
        ui.render_medical_disclaimer()
        st.markdown(
            f'<div style="font-size:11px; color: var(--text-faint); line-height:1.7;">'
            f'🍜 FoodDetector — Khóa luận tốt nghiệp<br>'
            f'<a href="{ui.GITHUB_URL}" target="_blank">Mã nguồn trên GitHub</a></div>',
            unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
# TAB 1 — THỂ TRẠNG & MỤC TIÊU
# ═════════════════════════════════════════════════════════════════════
def render_health_tab():
    st.markdown(ui.section_header(
        "🧬 Thể trạng & Mục tiêu dinh dưỡng",
        "Nhập thông tin của bạn để tính BMI, TDEE, nhu cầu dinh dưỡng hằng ngày và xuất phiếu PDF cá nhân."),
        unsafe_allow_html=True)

    with st.expander("📘 Mới sử dụng lần đầu? Xem hướng dẫn nhanh 4 bước", expanded=False):
        st.markdown(ui.quickstart_bar_html(), unsafe_allow_html=True)
        st.caption("💡 Xem chi tiết cách chụp ảnh với marker ArUco 30 mm và đọc kết quả ở tab **📘 Hướng dẫn** ở cuối thanh điều hướng.")

    profile = st.session_state.user_profile

    with st.container(border=True):
        r1_c1, r1_c2, r1_c3 = st.columns([1.6, 0.7, 0.9], gap="medium")
        with r1_c1:
            full_name = st.text_input(
                "Họ và tên",
                value=str(profile.get("full_name", "")),
                placeholder="VD: Nguyễn Văn A (hiển thị trên phiếu PDF)",
                key="profile_full_name",
            )
        with r1_c2:
            age = st.number_input("Tuổi", min_value=1, max_value=120, value=int(profile["age"]), key="profile_age")
        with r1_c3:
            sex = st.selectbox("Giới tính", ["male", "female"],
                               index=0 if profile["sex"] == "male" else 1,
                               format_func=lambda x: SEX_VI[x], key="profile_sex")

        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns([0.85, 0.85, 1.3, 1.0], gap="medium")
        with r2_c1:
            height = st.number_input("Chiều cao (cm)", min_value=50.0, max_value=250.0,
                                     value=float(profile["height"]), key="profile_height")
        with r2_c2:
            weight = st.number_input("Cân nặng (kg)", min_value=1.0, max_value=300.0,
                                     value=float(profile["weight"]), key="profile_weight")
        with r2_c3:
            af_keys = list(ACTIVITY_VI.keys())
            af_index = af_keys.index(profile["activity_factor"]) if profile["activity_factor"] in af_keys else 0
            activity_factor = st.selectbox("Mức độ vận động", af_keys, index=af_index,
                                           format_func=lambda x: ACTIVITY_VI[x],
                                           key="profile_activity_factor")
        with r2_c4:
            goal = st.selectbox("Mục tiêu sức khỏe", list(GOAL_VI.keys()),
                                index=list(GOAL_VI.keys()).index(profile["goal"]) if profile["goal"] in GOAL_VI else 1,
                                format_func=lambda x: GOAL_VI[x], key="profile_goal")

        user_note = st.text_input(
            "Ghi chú chế độ ăn / tình trạng sức khỏe (không bắt buộc)",
            value=str(profile.get("note", "")),
            placeholder="VD: Ít ăn mặn, tập gym 3 buổi/tuần...",
            key="profile_note",
        )

    profile = {
        "full_name": full_name.strip(),
        "age": age,
        "sex": sex,
        "weight": weight,
        "height": height,
        "activity_factor": activity_factor,
        "goal": goal,
        "note": user_note.strip(),
    }
    st.session_state.user_profile = profile

    bmi = calculate_bmi(weight, height)
    tdee = calculate_tdee_mifflin_st_jeor(weight, height, age, sex, activity_factor)
    bmr = tdee / float(activity_factor or 1.0)
    user_rda = compute_rda(profile, tdee)
    st.session_state.user_rda = user_rda
    bmi_label, bmi_color = ui.bmi_classify(bmi)

    st.markdown(ui.divider_dot("Chỉ số của bạn"), unsafe_allow_html=True)

    st.markdown(ui.kpi_row([
        ui.kpi_card("BMI", f"{bmi:.1f}", unit="kg/m²", sub=f"Phân loại: {bmi_label}",
                    icon="⚖️", accent="amber"),
        ui.kpi_card("TDEE", f"{tdee:.0f}", unit="kcal/ngày", sub="Tổng năng lượng tiêu hao",
                    icon="🔥", accent="red"),
        ui.kpi_card("Calo mục tiêu", f"{user_rda['Calories']:.0f}", unit="kcal/ngày",
                    sub=f"Mục tiêu: {GOAL_VI[goal]}", icon="🎯", accent="green"),
    ]), unsafe_allow_html=True)

    st.markdown(ui.kpi_row([
        ui.kpi_card("Protein mục tiêu", f"{user_rda['Protein']:.0f}", unit="g/ngày",
                    sub="1.6 g/kg cân nặng", icon="🍗", accent="blue"),
        ui.kpi_card("Chất béo", f"{user_rda['Fat']:.0f}", unit="g/ngày",
                    sub="25% năng lượng", icon="🥑", accent="purple"),
        ui.kpi_card("Đường (giới hạn)", f"{user_rda['Sugar']:.0f}", unit="g/ngày",
                    sub="khuyến nghị tối đa", icon="🍬", accent="teal"),
        ui.kpi_card("Muối (giới hạn)", f"{user_rda['Salt']:.0f}", unit="g/ngày",
                    sub="khuyến nghị tối đa", icon="🧂", accent="red"),
    ]), unsafe_allow_html=True)

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown(f'<div class="result-panel"><div class="section-title">📏 Thước đo BMI</div>'
                    f'{ui.bmi_gauge(bmi)}</div>', unsafe_allow_html=True)
        st.markdown(ui.macro_target_panel(user_rda, user_rda["Calories"]), unsafe_allow_html=True)
    with right:
        with st.container(border=True):
            st.markdown('<div class="section-title">📈 Dự báo cân nặng 12 tuần</div>'
                        '<div class="section-sub" style="margin-bottom:0.4rem;">Nếu duy trì mức thặng hụt/thặng dư calo của mục tiêu hiện tại '
                        '(±500 kcal/ngày ≈ ±0.45 kg/tuần)</div>', unsafe_allow_html=True)
            st.plotly_chart(ui.weight_projection_fig(weight, height, goal),
                            width="stretch")

    st.markdown(ui.divider_dot("Xuất phiếu thông tin dinh dưỡng"), unsafe_allow_html=True)
    display_name = full_name.strip() or "Khách hàng / Người dùng"
    carb_g = max(0.0, (user_rda["Calories"] * 0.55) / 4.0)
    with st.container(border=True):
        st.markdown(
            f'<div class="pdf-callout">'
            f'<div>'
            f'<div class="pdf-callout-title">📄 Phiếu Thông Tin & Nhu Cầu Dinh Dưỡng Cá Nhân — {display_name}</div>'
            f'<div class="pdf-callout-sub">'
            f'Bao gồm hồ sơ thể trạng (BMI {bmi:.1f} · BMR {bmr:.0f} · TDEE {tdee:.0f} kcal), '
            f'bảng nhu cầu hằng ngày ({user_rda["Calories"]:.0f} kcal · {user_rda["Protein"]:.0f}g đạm · '
            f'{carb_g:.0f}g carb · {user_rda["Fat"]:.0f}g chất béo · RNI 2016) và phân bổ 4 bữa ăn.'
            f'</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        pdf_bytes = generate_health_profile_pdf(
            profile=profile,
            bmi=bmi,
            bmi_label=bmi_label,
            bmr=bmr,
            tdee=tdee,
            user_rda=user_rda,
            goal_vi=GOAL_VI,
            sex_vi=SEX_VI,
            activity_vi=ACTIVITY_VI,
        )
        safe_slug = re.sub(r"[^A-Za-z0-9_-]+", "_", full_name.strip()).strip("_") or "CaNhan"
        pdf_filename = f"Phieu_Dinh_Duong_{safe_slug}_{datetime.datetime.now().strftime('%Y%m%d')}.pdf"
        st.download_button(
            label="📥 Xuất Phiếu Thông Tin Dinh Dưỡng (PDF)",
            data=pdf_bytes,
            file_name=pdf_filename,
            mime="application/pdf",
            type="primary",
            width="stretch",
            key="download_health_pdf_btn",
        )


# ═════════════════════════════════════════════════════════════════════
# TAB 2 — QUÉT MÓN ĂN
# ═════════════════════════════════════════════════════════════════════
def render_scan_tab():
    st.markdown(ui.section_header(
        "🍜 Quét món ăn",
        "Tải ảnh món ăn (ảnh đơn hoặc đa góc chụp) từ thiết bị của bạn để nhận diện và phân tích dinh dưỡng."),
        unsafe_allow_html=True)

    import volume_integration as _vi
    import pipeline_config as _pc
    _foodsam_ok = os.path.isdir(os.path.join(_pc.FOODSAM_REPO, "env"))
    _config_default = getattr(_pc, "SEGMENTATION_BACKEND", "sam2")
    _backend_options = ["mobilesam", "sam2", "foodsam"]

    def _backend_label(b):
        if b == "mobilesam":
            label = "MobileSAM — TinyViT box-prompted, nhanh nhất"
        elif b == "sam2":
            label = "SAM2 — Hiera-Small box-prompted"
        else:
            label = "FoodSAM — SAM2 + SETR FoodSeg103 + ingredient"
        if b == _config_default:
            label += "  ★ mặc định"
        return label

    _default_idx = (
        _backend_options.index(_config_default)
        if _config_default in _backend_options
        else 0
    )
    _yolo26_onnx_ok = os.path.exists(os.path.join(".", "model", "yolov26", "best.onnx"))

    with st.container(border=True):
        col_left, col_right = st.columns([1, 1.2], gap="large")
        with col_left:
            confidence = float(st.slider(
                "Ngưỡng tin cậy (confidence threshold)",
                min_value=10, max_value=100, value=30,
                help="Cao hơn → dự đoán chính xác hơn nhưng có thể bỏ sót món. "
                     "Thấp hơn → phát hiện được nhiều vật thể hơn.")) / 100
            use_ensemble = st.checkbox(
                "🤝 Bật Ensemble (YOLOv10b + YOLO26m ONNX)",
                value=bool(st.session_state.get("use_yolo_ensemble", False)),
                disabled=not _yolo26_onnx_ok,
                help=(
                    "Kết hợp 2 mô hình phát hiện độc lập trên VietFood67 (0 tham số tinh chỉnh): "
                    "tăng độ chính xác nhận diện đúng lớp (+5,6%), giảm hơn nửa ảnh bỏ sót 0-box (18 → 8), "
                    "đặc biệt hiệu quả khi dùng cùng chế độ Đa góc chụp (Multi-View Median). "
                    "Tốn thêm ~1,2 giây/ảnh trên CPU; tắt để giữ chế độ Nhanh mặc định."
                    + ("" if _yolo26_onnx_ok else " ⚠️ Chưa tìm thấy model/yolov26/best.onnx.")
                ),
            )
            st.session_state.use_yolo_ensemble = bool(use_ensemble and _yolo26_onnx_ok)
        with col_right:
            seg_backend = st.selectbox(
                "Backend phân đoạn (ước lượng khẩu phần)",
                _backend_options,
                format_func=_backend_label,
                index=_default_idx,
                help=("MobileSAM: phân đoạn theo bbox YOLO (TinyViT, nhẹ và nhanh nhất). "
                      "SAM2: phân đoạn theo bbox YOLO (Hiera-Small). FoodSAM: chạy trong môi "
                      "trường riêng, thêm nhãn ngữ nghĩa món và tách nguyên liệu "
                      "(trứng, rau...) ngoài bbox món — chậm hơn (~1-3 phút/ảnh). "
                      "Giá trị ban đầu lấy từ SEGMENTATION_BACKEND trong pipeline_config.py."
                      + ("" if _foodsam_ok else " ⚠️ Môi trường FoodSAM chưa sẵn sàng — "
                         "chọn FoodSAM sẽ fallback về dinh dưỡng phần chuẩn.")),
            )
            st.session_state.seg_backend = seg_backend

            exp_c1, exp_c2 = st.columns(2, gap="small")
            with exp_c1:
                with st.expander("🚩 Ngưỡng tin cậy"):
                    st.markdown("""
                    - **≥ 50%**: chính xác cao, ít báo nhầm, dễ bỏ sót món khó.
                    - **< 50%**: độ bao phủ cao hơn, phù hợp ảnh nhiều món nhỏ.
                    """)
            with exp_c2:
                with st.expander("🚦 Màu dinh dưỡng"):
                    ui.traffic_legend(st)

    st.markdown(ui.divider_dot("Chọn chế độ quét ảnh"), unsafe_allow_html=True)

    model1 = load_model()

    input_mode = st.radio(
        "Chế độ quét ảnh",
        ["📁 Tải ảnh lên", "📐 Đa góc chụp (Multi-View)"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if input_mode == "📁 Tải ảnh lên":
        _render_image_mode(confidence, model1)
    else:
        _render_multiview_mode(confidence, model1)


def _render_image_mode(confidence, model1):
    with st.expander("📖 Hướng dẫn: tải ảnh lên"):
        st.markdown("""
        - Tải ảnh món ăn từ máy (**PNG/JPG/JPEG**) — ảnh chụp ngang, đủ sáng cho kết quả tốt nhất.
        - Sau khi dự đoán: ảnh có khung nhận diện, bảng dinh dưỡng từng món, biểu đồ macro và các nút tải xuống (ảnh / CSV / JSON).
        - Nếu ảnh có marker ArUco 30 mm, hệ thống sẽ ước lượng **khối lượng thực tế** bằng phân đoạn + bản đồ chiều sâu.
        """)
    uploaded_file = st.file_uploader("Chọn ảnh món ăn", accept_multiple_files=False,
                                     type=["png", "jpg", "jpeg"])
    if uploaded_file:
        detect_image(confidence, model=model1, uploaded_file=uploaded_file)


def _render_multiview_mode(confidence, model1):
    with st.expander("📖 Hướng dẫn: phân tích đa góc chụp (Multi-View Median)"):
        st.markdown("""
        - Tải lên **2–5 ảnh** (khuyến nghị **3 góc chụp khác nhau**, nghiêng nhẹ ~15°–35°) của **cùng một bữa ăn** có đặt **marker ArUco 30 mm**.
        - Hệ thống tự động ước lượng từng góc rồi **gộp trung vị (0 tham số)** để khử nhiễu góc chụp 3D và lọc bỏ phát hiện nhiễu đơn góc (giảm sai số E2E trọn bữa ~6–10 điểm %).
        - Gợi ý: tích thêm tùy chọn **Ensemble (YOLOv10b + YOLO26m ONNX)** bên trên để đạt độ chính xác cao nhất.
        """)
    uploaded_files = st.file_uploader(
        "Chọn 2–5 ảnh từ các góc chụp khác nhau của cùng bữa ăn",
        accept_multiple_files=True,
        type=["png", "jpg", "jpeg"],
        key="multiview_uploader",
    )
    if uploaded_files:
        if len(uploaded_files) > 5:
            st.warning("⚠️ Chỉ xử lý tối đa 5 ảnh đầu tiên để đảm bảo tốc độ phản hồi.")
            uploaded_files = uploaded_files[:5]
        detect_multi_view_images(confidence, uploaded_files=uploaded_files, model=model1)


# ═════════════════════════════════════════════════════════════════════
# TAB 3 — TƯ VẤN DINH DƯỠNG (CHAT)
# ═════════════════════════════════════════════════════════════════════
def render_chat_tab():
    provider = resolve_llm_backend()
    st.markdown(ui.section_header(
        "💬 Tư vấn Dinh dưỡng",
        "Hỏi về calo, tỷ lệ dinh dưỡng, thực đơn lành mạnh dựa trên bữa ăn "
        "vừa quét và thể trạng của bạn."), unsafe_allow_html=True)

    api_key = get_secret("GEMINI_API_KEY")
    cerebras_api_key = get_secret("CEREBRAS_API_KEY")
    openrouter_api_key = get_secret("OPENROUTER_API_KEY")
    cloudflare_account_id = get_secret("CLOUDFLARE_ACCOUNT_ID")
    cloudflare_api_token = get_secret("CLOUDFLARE_API_TOKEN")

    llm_provider = provider

    if llm_provider == "Ollama (Local)":
        pass  # Không cần API key
    elif llm_provider == "Gemini":
        if not api_key:
            st.info("💡 **Gợi ý**: Chưa cấu hình `GEMINI_API_KEY` trong `.streamlit/secrets.toml` hoặc biến môi trường.")
            _render_chat_welcome(
                "Xin chào! Đây là mục Tư vấn Dinh dưỡng. 🥗\n\n"
                "Sau khi cấu hình `GEMINI_API_KEY` trong `.streamlit/secrets.toml`, hệ thống có thể hỗ trợ bạn:\n"
                "- Phân tích hàm lượng calo và dinh dưỡng trong thực đơn của bạn.\n"
                "- Đưa ra gợi ý ăn uống cân đối phù hợp với các món ăn Việt Nam.\n"
                "- Lập thực đơn giảm cân, tăng cơ hoặc giữ dáng theo TDEE.")
            return
        try:
            genai.configure(api_key=api_key)
        except Exception as e:
            st.error(f"Lỗi cấu hình API Key: {e}")
            return
    elif llm_provider == "Cerebras":
        if not cerebras_api_key:
            st.info("💡 **Gợi ý**: Chưa cấu hình `CEREBRAS_API_KEY` trong `.streamlit/secrets.toml` hoặc biến môi trường.")
            _render_chat_welcome(
                "Xin chào! Đây là mục Tư vấn Dinh dưỡng. 🥗\n\n"
                "Hãy cấu hình `CEREBRAS_API_KEY` trong `.streamlit/secrets.toml` để kích hoạt.")
            return
    elif llm_provider == "OpenRouter":
        if not openrouter_api_key:
            st.info("💡 **Gợi ý**: Chưa cấu hình `OPENROUTER_API_KEY` trong `.streamlit/secrets.toml` hoặc biến môi trường.")
            _render_chat_welcome(
                "Xin chào! Đây là mục Tư vấn Dinh dưỡng. 🥗\n\n"
                "Hãy cấu hình `OPENROUTER_API_KEY` trong `.streamlit/secrets.toml` để kích hoạt.")
            return
    elif llm_provider == "Cloudflare":
        if cloudflare_account_id and cloudflare_account_id.strip().startswith("cfut_"):
            st.error("⚠️ **Cấu hình nhầm**: chuỗi `cfut_...` là **Cloudflare API Token**, không phải "
                     "**Account ID**! Vui lòng cập nhật đúng chuỗi 32 ký tự `CLOUDFLARE_ACCOUNT_ID` "
                     "trong `.streamlit/secrets.toml`.")
            return
        if not cloudflare_account_id or not cloudflare_api_token:
            st.info("💡 **Gợi ý**: Chưa cấu hình `CLOUDFLARE_ACCOUNT_ID` và `CLOUDFLARE_API_TOKEN` "
                    "trong `.streamlit/secrets.toml` hoặc biến môi trường.")
            _render_chat_welcome(
                "Xin chào! Đây là mục Tư vấn Dinh dưỡng. 🥗\n\n"
                "Hãy cấu hình `CLOUDFLARE_ACCOUNT_ID` và `CLOUDFLARE_API_TOKEN` trong `.streamlit/secrets.toml` "
                "để kích hoạt.")
            return

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    _banner_dishes = st.session_state.get("last_detected_dishes")
    _banner_nutri = st.session_state.get("last_total_nutrition")
    if isinstance(_banner_dishes, dict) and _banner_dishes and isinstance(_banner_nutri, dict):
        _b_prof = st.session_state.get("user_profile") or {}
        _b_rda = st.session_state.get("user_rda") or {}
        _b_goal_vi = GOAL_VI.get(_b_prof.get("goal", "maintain"), "Giữ cân")
        _b_tgt_k = int(round(float(_b_rda.get("Calories", 2000.0) or 2000.0)))
        _b_tgt_p = round(float(_b_rda.get("Protein", 60.0) or 60.0), 1)
        _b_tot_k = int(round(float(_banner_nutri.get("Calories", 0.0) or 0.0)))
        _b_tot_p = round(float(_banner_nutri.get("Protein", 0.0) or 0.0), 1)
        _b_rem_k = max(0, _b_tgt_k - _b_tot_k)
        _b_rem_p = max(0.0, round(_b_tgt_p - _b_tot_p, 1))
        _b_names = ", ".join(
            re.sub(r"\s*\([^)]*\)\s*", " ", str(n)).strip() or str(n)
            for n in _banner_dishes.keys()
        )
        st.markdown(
            f'<div class="about-callout" style="margin-bottom:0.75rem;">'
            f'<p style="margin:0 0 4px 0;">🍽️ <b>Bữa ăn đang nhớ từ Tab Quét:</b> {_b_names} '
            f'(<code>{_b_tot_k} kcal</code> · <code>{_b_tot_p:.1f}g Protein</code>)</p>'
            f'<p style="margin:0;color:var(--text-muted);">'
            f'📐 <b>Phép trừ mục tiêu ({_b_goal_vi}):</b> <code>{_b_tgt_k} − {_b_tot_k} = {_b_rem_k} kcal</code> '
            f'còn lại trong ngày (còn thiếu <code>{_b_rem_p:.1f}g</code> Protein) — chọn gợi ý bên dưới hoặc đặt câu hỏi để AI gợi ý món tiếp theo.</p>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if st.session_state.chat_messages:
        _, clear_col = st.columns([4.8, 1.4])
        with clear_col:
            if st.button("🗑️ Xóa hội thoại", key="clear_chat_btn", width="stretch"):
                st.session_state.chat_messages = []
                st.rerun()

    chat_container = st.container(height=620, border=True)

    with chat_container:
        for message in st.session_state.chat_messages:
            content_str = str(message.get("content", "")) if message.get("content") is not None else ""
            if content_str and content_str.strip() and content_str.strip().lower() != "none":
                with st.chat_message(message["role"]):
                    if message.get("reasoning_details"):
                        with st.expander("💭 Phân tích chi tiết"):
                            st.write(message["reasoning_details"])
                    st.markdown(content_str)

        selected_suggestion = None
        if not st.session_state.chat_messages:
            st.markdown(ui.chat_empty_hero(), unsafe_allow_html=True)
            st.markdown("**💡 Câu hỏi gợi ý:**")
            suggestions = [
                "Món phở bò chứa bao nhiêu calo và protein?",
                "Gợi ý thực đơn tăng cơ với các món ăn Việt",
                "Bữa ăn có bún chả và chả giò có lành mạnh không?",
                "Làm sao để giảm cân mà vẫn ăn cơm tấm?"
            ]
            last_dishes = st.session_state.get("last_detected_dishes")
            if last_dishes:
                short_names = [
                    re.sub(r"\s*\([^)]*\)\s*", " ", str(n)).strip() or str(n)
                    for n in last_dishes.keys()
                ]
                dishes_label = ", ".join(short_names[:3])
                last_n = st.session_state.get("last_total_nutrition") or {}
                tot_k = int(round(float(last_n.get("Calories", 0) or 0)))
                rda_k = int(round(float((st.session_state.get("user_rda") or {}).get("Calories", 2000) or 2000)))
                rem_k = max(0, rda_k - tot_k)
                suggestions.insert(
                    0,
                    f"Phân tích món {dishes_label} vừa quét ({tot_k} kcal): trừ calo còn lại hôm nay ({rem_k} kcal) và gợi ý các món tiếp theo đủ mục tiêu",
                )
                if len(suggestions) > 4:
                    suggestions.pop()
            cols = st.columns(2)
            for idx, sug in enumerate(suggestions):
                col = cols[idx % 2]
                if col.button(sug, key=f"sug_{idx}", width="stretch"):
                    selected_suggestion = sug

    prompt = st.chat_input("Hỏi về calo, tỷ lệ dinh dưỡng hoặc thực đơn món Việt...")

    if selected_suggestion:
        prompt = selected_suggestion

    if prompt:
        with chat_container:
            with st.chat_message("user"):
                st.markdown(prompt)
            st.session_state.chat_messages.append({"role": "user", "content": prompt})

            with st.chat_message("assistant"):
                message_placeholder = st.empty()
                with st.spinner("Đang tổng hợp phân tích..."):
                    try:
                        last_dishes = st.session_state.get("last_detected_dishes")
                        last_nutri = st.session_state.get("last_total_nutrition")
                        last_items = st.session_state.get("last_nutrition_items") or []
                        user_profile = st.session_state.get("user_profile")
                        user_rda = st.session_state.get("user_rda")
                        meal_context = ""
                        from nutrition_rule_engine import (
                            _dish_prompt_label,
                            ensure_complete_meal_suggestions,
                            plan_full_day_menu,
                            plan_remaining_meals,
                            suggest_next_meals,
                        )
                        goal_key = user_profile.get("goal", "maintain") if user_profile else "maintain"
                        exclude_set = set(last_dishes.keys()) if isinstance(last_dishes, dict) else set()
                        target_kcal = int(round(float(user_rda.get("Calories", 2000.0) if user_rda else 2000.0)))
                        target_protein = round(float(user_rda.get("Protein", 60.0) if user_rda else 60.0), 1)
                        rem_kcal = 0.0
                        rem_protein = 0.0
                        if last_nutri:
                            items_str = []
                            for it in last_items:
                                m_g = it.get("mass", "—")
                                n_d = it.get("nutrition", {})
                                c_kcal = n_d.get("Calories", 0)
                                p_g = n_d.get("Protein", 0)
                                f_g = n_d.get("Fat", 0)
                                cb_g = n_d.get("Carbs", 0)
                                items_str.append(f"- {it.get('name')}: khối lượng đo được là {m_g}g ({c_kcal} kcal, {p_g}g đạm, {f_g}g chất béo, {cb_g}g carb)")
                            
                            items_desc = "\n".join(items_str) if items_str else (", ".join(last_dishes.keys()) if last_dishes else "")
                            tot_kcal_raw = float(last_nutri.get("Calories", 0.0) or 0.0)
                            tot_kcal = int(round(tot_kcal_raw))
                            tot_p = round(float(last_nutri.get("Protein", 0.0) or 0.0), 1)
                            tot_f = round(float(last_nutri.get("Fat", 0.0) or 0.0), 1)
                            tot_c = round(float(last_nutri.get("Carbs", 0.0) or 0.0), 1)

                            target_kcal = int(round(float(user_rda.get("Calories", 2000.0) if user_rda else 2000.0)))
                            target_protein = round(float(user_rda.get("Protein", 60.0) if user_rda else 60.0), 1)
                            goal_str = GOAL_VI.get(goal_key, str(goal_key))
                            rem_kcal = float(max(0, target_kcal - tot_kcal))
                            rem_protein = max(0.0, round(target_protein - tot_p, 1))
                            pct_kcal = round((tot_kcal / max(target_kcal, 1)) * 100)

                            meal_plan = plan_remaining_meals(
                                remaining_kcal=rem_kcal,
                                remaining_protein_g=rem_protein,
                                goal=goal_key,
                                exclude_dishes=exclude_set,
                                limit=3,
                            )
                            cand_meals = meal_plan["single_options"]
                            cand_lines = "\n".join(
                                f"- Lựa chọn {idx + 1} (chỉ ăn 1 món này cho 1 bữa): {_dish_prompt_label(m)}: {m['calories_kcal']} kcal, Protein {m['protein_g']}g, Fat {m['fat_g']}g, Carb {m['carbs_g']}g"
                                for idx, m in enumerate(cand_meals)
                            ) or "- Lựa chọn 1: Rau luộc + Canh thanh đạm (400g): 129.5 kcal, Protein 11.1g"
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

                            meal_context = (
                                f"\n\n[DỮ LIỆU ĐỊNH LƯỢNG THỰC TẾ BỮA ĂN VỪA QUÉT]:\n"
                                f"{items_desc}\n"
                                f"• Năng lượng bữa vừa ăn: {tot_kcal} kcal (chiếm {pct_kcal}% mục tiêu ngày; Protein: {tot_p:.1f}g, Fat: {tot_f:.1f}g, Carb: {tot_c:.1f}g).\n\n"
                                f"[MỤC TIÊU THỂ TRẠNG VÀ PHÉP TRỪ CALO CỦA NGƯỜI DÙNG]:\n"
                                f"• Mục tiêu: {goal_str} | Mục tiêu cả ngày: {target_kcal} kcal, {target_protein:.1f}g Protein.\n"
                                f"• PHÉP TÍNH TRỪ CALO CỤ THỂ: {target_kcal} kcal - {tot_kcal} kcal = CÒN LẠI {rem_kcal:.0f} kcal cho các bữa tiếp theo (Protein còn thiếu: {rem_protein:.1f}g).\n\n"
                                f"[LỰA CHỌN ĐƠN LẺ TỪ CSDL NIN]:\n{cand_lines}{pair_txt}\n\n"
                                f"QUY TẮC TRÌNH BÀY (viết đủ 3 mục với đúng 3 tiêu đề dưới đây, giữ tiêu đề sạch đẹp không thêm ghi chú ngoặc đơn, không dùng dấu backtick):\n"
                                f"- Tiêu đề '### 1. Nhận xét bữa vừa quét': viết đúng 2 câu ngắn nêu {tot_kcal} kcal (chiếm {pct_kcal}% mục tiêu ngày) và cân bằng chất dinh dưỡng.\n"
                                f"- Tiêu đề '### 2. Phép trừ calo & protein còn lại': 2 gạch đầu dòng ghi đúng {target_kcal} - {tot_kcal} = {rem_kcal:.0f} kcal còn lại và thiếu {rem_protein:.1f}g Protein ({target_protein:.1f} - {tot_p:.1f}).\n"
                                f"- Tiêu đề '### 3. Gợi ý các món ăn tiếp theo trong ngày': BẮT BUỘC ghi rõ định lượng từng thành phần (ví dụ 150g cơm (1 chén) + 150g thịt/ức gà + 100g rau xanh) từ [PHƯƠNG ÁN {len(m_plan) or 2} BỮA CÂN ĐỐI] và/hoặc [LỰA CHỌN ĐƠN LẺ]; nếu nêu lựa chọn đơn lẻ PHẢI viết chữ 'Hoặc' giữa từng lựa chọn để biết chỉ chọn 1; tổng Protein KHÔNG vượt quá {rem_protein + 8:.0f}g. TUYỆT ĐỐI KHÔNG bịa tên món lạ."
                            )
                        elif user_rda:
                            goal_str = GOAL_VI.get(goal_key, str(goal_key))
                            day_plan = plan_full_day_menu(target_kcal, target_protein, goal=goal_key)
                            day_lines = "\n".join(
                                f"- {slot}: {_dish_prompt_label(m)}: {m['calories_kcal']} kcal, Protein {m['protein_g']}g"
                                for slot, m in (day_plan.get("meals") or [])
                            )
                            cand_meals = suggest_next_meals(
                                remaining_kcal=target_kcal * 0.4,
                                remaining_protein_g=target_protein * 0.4,
                                goal=goal_key,
                                limit=3,
                            )
                            cand_lines = "\n".join(
                                f"- {_dish_prompt_label(m)}: {m['calories_kcal']} kcal, Protein {m['protein_g']}g"
                                for m in cand_meals
                            )
                            meal_context = (
                                f"\n\n[MỤC TIÊU THỂ TRẠNG NGƯỜI DÙNG]:\n"
                                f"• Mục tiêu: {goal_str} | Mục tiêu ngày: {target_kcal} kcal/ngày, {target_protein:.0f}g Protein.\n"
                                f"[THỰC ĐƠN MẪU CẢ NGÀY CHUẨN CSDL NIN ({day_plan.get('total_kcal', 0):.0f} kcal, {day_plan.get('total_protein', 0):.1f}g Protein)]:\n{day_lines}\n"
                                f"[MÓN ĐƠN LẺ THAM KHẢO]:\n{cand_lines}\n"
                                f"• Nếu người dùng hỏi thực đơn cả ngày/theo mục tiêu, BẮT BUỘC liệt kê đủ Bữa sáng, Bữa trưa, Bữa tối (và Bữa phụ nếu có) kèm định lượng chi tiết cơm/thịt/rau sao cho gần mục tiêu {target_kcal} kcal · {target_protein:.0f}g Protein. Không bịa tên món lạ."
                            )

                        rag_context = retrieve_context(
                            query=prompt,
                            detected_foods=last_dishes,
                            top_k=3
                        )

                        system_context = (
                            "Bạn là chuyên gia tư vấn dinh dưỡng chuyên sâu về ẩm thực Việt Nam.\n"
                            "Nhiệm vụ: Phân tích chính xác số liệu bữa ăn, trừ calo theo mục tiêu ngày và đề xuất món ăn Việt từ danh sách CSDL NIN được cung cấp.\n"
                            "Phong cách: Đi thẳng vào vấn đề, khoa học, súc tích, không dùng lời khuyên rập khuôn, tuyệt đối không bịa đặt tên món ăn.\n"
                            "LƯU Ý Y TẾ: Số liệu mang tính tham khảo dinh dưỡng. Khi hỏi về bệnh lý nặng, khuyên tham khảo bác sĩ.\n"
                            f"{rag_context}"
                            f"{meal_context}"
                        )

                        def _publish_reply(raw_text: str, extra_reasoning=None):
                            cleaned = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.DOTALL).strip()
                            if cleaned and not cleaned.startswith("❌"):
                                cleaned = ensure_complete_meal_suggestions(
                                    cleaned,
                                    rem_kcal if last_nutri else float(target_kcal),
                                    rem_protein if last_nutri else target_protein,
                                    goal=goal_key,
                                    exclude_dishes=exclude_set if last_nutri else None,
                                    user_prompt=prompt,
                                    full_day_mode=not bool(last_nutri),
                                )
                            message_placeholder.markdown(cleaned)
                            entry = {"role": "assistant", "content": cleaned}
                            if extra_reasoning is not None:
                                entry["reasoning_details"] = extra_reasoning
                            st.session_state.chat_messages.append(entry)

                        if llm_provider == "Ollama (Local)":
                            ollama_host = st.session_state.get("ollama_host", "http://localhost:11434").rstrip("/")
                            model_id = st.session_state.get("ollama_model", "dinhduong-ai")
                            import requests
                            payload = {
                                "model": model_id,
                                "messages": [{"role": "system", "content": system_context}] + st.session_state.chat_messages,
                                "stream": True,
                                "options": {
                                    "temperature": 0.15,
                                    "top_p": 0.85,
                                    "repeat_penalty": 1.15,
                                    "num_predict": 1200
                                }
                            }
                            try:
                                res = requests.post(f"{ollama_host}/api/chat", json=payload, stream=True, timeout=60)
                                if res.status_code == 200:
                                    response_text = ""
                                    thinking_text = ""
                                    for line in res.iter_lines():
                                        if line:
                                            chunk = json.loads(line.decode("utf-8"))
                                            msg = chunk.get("message", {})
                                            token = msg.get("content", "")
                                            thinking = msg.get("thinking", "")
                                            
                                            if token:
                                                response_text += token
                                                disp = (f"> 💭 *Phân tích trung gian: {thinking_text[:120]}...*\n\n" if thinking_text else "") + response_text
                                                message_placeholder.markdown(disp + "▌")
                                            elif thinking:
                                                thinking_text += thinking
                                                message_placeholder.markdown(f"⏳ *Đang tổng hợp phân tích ({len(thinking_text)} ký tự)...*")
                                                
                                    final_disp = (f"> 💭 *Phân tích trung gian: {thinking_text[:120]}...*\n\n" if thinking_text else "") + response_text
                                    output = final_disp if final_disp.strip() else (thinking_text if thinking_text.strip() else "*(Không nhận được phản hồi từ mô hình)*")
                                    _publish_reply(output)
                                else:
                                    message_placeholder.markdown(f"❌ Lỗi từ Ollama (Mã lỗi {res.status_code}): {res.text}")
                            except Exception as e:
                                message_placeholder.markdown(f"❌ Không thể kết nối tới Ollama tại {ollama_host}: {e}")
                            return

                        if llm_provider.startswith("Cerebras"):
                            model_id = st.session_state.get("cerebras_model", "gpt-oss-120b")
                            import requests
                            headers = {
                                "Authorization": f"Bearer {cerebras_api_key}",
                                "Content-Type": "application/json"
                            }
                            payload = {
                                "model": model_id,
                                "messages": [{"role": "system", "content": system_context}] + st.session_state.chat_messages
                            }
                            res = requests.post("https://api.cerebras.ai/v1/chat/completions", headers=headers, json=payload)
                            if res.status_code == 200:
                                response_text = res.json()["choices"][0]["message"]["content"]
                                _publish_reply(response_text)
                            else:
                                message_placeholder.markdown(f"❌ Lỗi từ Cerebras API (Mã lỗi {res.status_code}): {res.text}")
                            return
                        if llm_provider == "OpenRouter":
                            model_id = st.session_state.get("openrouter_model", "google/gemini-2.5-flash:free")
                            import requests
                            headers = {
                                "Authorization": f"Bearer {openrouter_api_key}",
                                "Content-Type": "application/json"
                            }
                            payload_messages = []
                            for msg in st.session_state.chat_messages:
                                m = {"role": msg["role"], "content": msg["content"]}
                                if "reasoning_details" in msg and msg["reasoning_details"]:
                                    m["reasoning_details"] = msg["reasoning_details"]
                                payload_messages.append(m)
                            payload = {
                                "model": model_id,
                                "messages": [{"role": "system", "content": system_context}] + payload_messages,
                                "reasoning": {"enabled": True},
                                "max_tokens": 4000
                            }
                            res = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=payload)
                            if res.status_code == 200:
                                data = res.json()
                                assistant_msg = data["choices"][0]["message"]
                                response_text = assistant_msg.get("content", "")
                                reasoning_details = assistant_msg.get("reasoning_details")
                                if reasoning_details:
                                    with st.expander("💭 Phân tích chi tiết"):
                                        st.write(reasoning_details)
                                _publish_reply(response_text, extra_reasoning=reasoning_details)
                            else:
                                message_placeholder.markdown(f"❌ Lỗi từ OpenRouter API (Mã lỗi {res.status_code}): {res.text}")
                            return
                        if llm_provider == "Cloudflare":
                            cf_account_id = cloudflare_account_id.strip()
                            cf_api_token = cloudflare_api_token.strip()
                            model_id = st.session_state.get("cloudflare_model", "@cf/meta/llama-3.1-8b-instruct").strip()
                            import requests
                            headers = {
                                "Authorization": f"Bearer {cf_api_token}",
                                "Content-Type": "application/json"
                            }
                            payload_messages = []
                            if system_context and str(system_context).strip():
                                payload_messages.append({"role": "system", "content": str(system_context).strip()})
                            for msg in st.session_state.chat_messages:
                                role = str(msg.get("role", "user"))
                                content = msg.get("content")
                                if content is None:
                                    continue
                                if isinstance(content, list):
                                    text_parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
                                    content = " ".join(text_parts)
                                else:
                                    content = str(content)
                                if content.strip():
                                    payload_messages.append({"role": role, "content": content.strip()})
                            url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account_id}/ai/v1/chat/completions"
                            res = requests.post(url, headers=headers, json={"model": model_id, "messages": payload_messages})
                            # If v1 OpenAI endpoint is not enabled or returns 404/400, fallback to direct run endpoint
                            if res.status_code in [404, 400]:
                                url_fallback = f"https://api.cloudflare.com/client/v4/accounts/{cf_account_id}/ai/run/{model_id}"
                                res_fallback = requests.post(url_fallback, headers=headers, json={"messages": payload_messages})
                                if res_fallback.status_code == 200:
                                    res = res_fallback
                            if res.status_code == 200:
                                data = res.json()
                                response_text = ""
                                if isinstance(data, dict):
                                    if "choices" in data and isinstance(data["choices"], list) and len(data["choices"]) > 0:
                                        msg_obj = data["choices"][0].get("message", {})
                                        if isinstance(msg_obj, dict) and msg_obj.get("content"):
                                            response_text = str(msg_obj["content"])
                                    if not response_text and "result" in data and isinstance(data["result"], dict):
                                        if data["result"].get("response"):
                                            response_text = str(data["result"]["response"])
                                        elif "choices" in data["result"] and isinstance(data["result"]["choices"], list) and len(data["result"]["choices"]) > 0:
                                            msg_obj = data["result"]["choices"][0].get("message", {})
                                            if isinstance(msg_obj, dict) and msg_obj.get("content"):
                                                response_text = str(msg_obj["content"])
                                if not response_text or not response_text.strip() or response_text.strip().lower() == "none":
                                    response_text = "❌ Không nhận được câu trả lời từ mô hình Cloudflare AI này (Phản hồi rỗng). Vui lòng đổi sang mô hình `@cf/meta/llama-3.1-8b-instruct` ở thanh bên."
                                _publish_reply(response_text)
                            else:
                                err_msg = f"❌ Lỗi từ Cloudflare Workers AI (Mã lỗi {res.status_code}): {res.text}"
                                if res.status_code == 403 and "Free plan" in res.text:
                                    err_msg = f"❌ **Lỗi 403**: Mô hình `{model_id}` yêu cầu tài khoản Cloudflare Workers trả phí (Paid plan).\n\n👉 Vui lòng chuyển sang mô hình miễn phí như `@cf/meta/llama-3.1-8b-instruct` hoặc `@cf/deepseek-ai/deepseek-r1-distill-qwen-32b` ở thanh bên."
                                message_placeholder.markdown(err_msg)
                            return

                        # Gemini (mặc định)
                        working_model = st.session_state.get("working_model_name", "")
                        if working_model:
                            model = genai.GenerativeModel(working_model, system_instruction=system_context)
                            chat = model.start_chat(history=[])
                            response = chat.send_message(prompt)
                            _publish_reply(response.text)
                        else:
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
                                    chat = model.start_chat(history=[])
                                    response = chat.send_message(prompt)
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
                                _publish_reply(response_text)
                            else:
                                message_placeholder.markdown(f"❌ Đã xảy ra lỗi khi kết nối với Gemini API: {last_error}")
                    except Exception as e:
                        message_placeholder.markdown(f"❌ Đã xảy ra lỗi khi kết nối với API: {e}")


def _render_chat_welcome(welcome_text):
    with st.chat_message("assistant"):
        st.markdown(welcome_text)
    if not st.session_state.get("chat_messages"):
        st.markdown("**💡 Câu hỏi gợi ý:**")
        suggestions = [
            "Món phở bò chứa bao nhiêu calo và protein?",
            "Gợi ý thực đơn tăng cơ với các món ăn Việt",
            "Bữa ăn có bún chả và chả giò có lành mạnh không?",
            "Làm sao để giảm cân mà vẫn ăn cơm tấm?"
        ]
        cols = st.columns(2)
        for idx, sug in enumerate(suggestions):
            cols[idx % 2].button(sug, key=f"welcome_sug_{idx}", width="stretch")


# ═════════════════════════════════════════════════════════════════════
# TAB 4 — VỀ MÔ HÌNH & DỮ LIỆU
# ═════════════════════════════════════════════════════════════════════
def render_about_tab():
    st.markdown(ui.section_header(
        "📖 Về FoodDetector",
        "Hệ thống nhận diện món ăn Việt Nam và phân tích dinh dưỡng tự động."), unsafe_allow_html=True)

    st.markdown(ui.divider_dot("Kiến trúc xử lý 4 giai đoạn"), unsafe_allow_html=True)
    st.markdown(ui.pipeline_steps(), unsafe_allow_html=True)

    st.markdown(ui.metric_chips([
        ("30,360", "ảnh trong dataset"),
        ("68", "lớp món ăn"),
        ("123,644", "ảnh sau tăng cường"),
        ("mAP50 · 0.95", "độ chính xác"),
    ]), unsafe_allow_html=True)

    st.markdown(ui.divider_dot("Bộ dữ liệu VietFood67"), unsafe_allow_html=True)
    st.markdown("""
    Bộ dữ liệu gồm **30,360 ảnh** với **68 lớp** (67 món ăn Việt Nam + 1 lớp nhận diện **con người**),
    chia theo tỉ lệ **70% / 20% / 10%**: **21,264** ảnh train · **6,074** ảnh test · **3,022** ảnh valid.
    """)

    import class_names as cn_module
    with st.expander("📋 Xem danh sách đầy đủ 68 lớp món ăn (VietFood67)"):
        rows = "\n".join(
            f"| {i} | {c['name']} |" for i, c in enumerate(cn_module.class_names[:34]))
        rows2 = "\n".join(
            f"| {i + 34} | {c['name']} |" for i, c in enumerate(cn_module.class_names[34:]))
        header = "| ID | Món ăn |\n|----|--------|"
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.markdown(header + "\n" + rows)
        with col2:
            st.markdown(header + "\n" + rows2)

    st.markdown(ui.divider_dot("Quy trình xây dựng dữ liệu"), unsafe_allow_html=True)
    ic1, ic2, ic3 = st.columns(3, gap="medium")
    with ic1:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">🔍 Thu thập dữ liệu</div>
            <p>Ảnh đa dạng góc chụp từ <b>Google, Facebook, ShopeeFood</b>, khung hình trích xuất từ
            <b>YouTube / Shorts</b> (Roboflow) và ảnh chụp thực tế bằng điện thoại.</p>
        </div>
        """, unsafe_allow_html=True)
    with ic2:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">✍️ Gán nhãn dữ liệu</div>
            <p>Gán nhãn bounding box trên <b>Roboflow</b>. Huấn luyện trước mô hình YOLOv10m rồi
            kết hợp <b>Auto Label</b> và rà soát thủ công toàn bộ tập dữ liệu.</p>
        </div>
        """, unsafe_allow_html=True)
    with ic3:
        st.markdown("""
        <div class="info-card">
            <div class="info-card-title">⚙️ Tăng cường dữ liệu</div>
            <p>Áp dụng cắt bbox (zoom 5–20%), lật dọc, chỉnh sáng (±15%) và <b>Mosaic</b>,
            nâng tổng quy mô lên <b>123,644 ảnh</b> huấn luyện.</p>
        </div>
        """, unsafe_allow_html=True)


# ═════════════════════════════════════════════════════════════════════
# TAB 5 — HƯỚNG DẪN SỬ DỤNG (CUỐI THANH ĐIỀU HƯỚNG)
# ═════════════════════════════════════════════════════════════════════
def render_guide_tab():
    st.markdown(ui.section_header(
        "📘 Hướng dẫn sử dụng & Marker ArUco 30 mm",
        "Hướng dẫn 4 bước sử dụng, tệp Marker ArUco chuẩn 30 mm (PDF/PNG) và quy tắc chụp ảnh để đo khối lượng thực tế."),
        unsafe_allow_html=True)

    st.markdown(ui.user_guide_cards(), unsafe_allow_html=True)

    st.markdown(ui.divider_dot("Tài liệu & Hướng dẫn sử dụng Marker ArUco 30 mm"), unsafe_allow_html=True)
    aruco_pdf = Path("assets/aruco/Online ArUco marker sheet generator.pdf")
    aruco_png = Path("assets/aruco/aruco_marker_sheet_30mm.png")
    aruco_preview = Path("assets/aruco/aruco_preview_grid.png")
    with st.container(border=True):
        a1, a2 = st.columns([1, 1], gap="large")
        with a1:
            preview_src = aruco_preview if aruco_preview.exists() else aruco_png
            if preview_src.exists():
                st.image(str(preview_src), caption="Mẫu ArUco Marker 30 mm (DICT_ARUCO_ORIGINAL · ID 0–10)", width="stretch")
            dl_c1, dl_c2 = st.columns(2, gap="small")
            with dl_c1:
                if aruco_pdf.exists():
                    st.download_button(
                        "📥 Tải file Marker (PDF)",
                        data=aruco_pdf.read_bytes(),
                        file_name="Online ArUco marker sheet generator.pdf",
                        mime="application/pdf",
                        type="primary",
                        width="stretch",
                        key="dl_aruco_pdf_btn",
                    )
            with dl_c2:
                if aruco_png.exists():
                    st.download_button(
                        "🖼️ Tải ảnh Marker (PNG)",
                        data=aruco_png.read_bytes(),
                        file_name="aruco_marker_sheet_30mm.png",
                        mime="image/png",
                        width="stretch",
                        key="dl_aruco_png_btn",
                    )
        with a2:
            st.markdown("""
#### 📐 Hướng dẫn sử dụng Marker ArUco 30 mm

1. **In đúng tỷ lệ 100% (`Actual size`)**: tải file PDF hoặc PNG bên cạnh (bộ `DICT_ARUCO_ORIGINAL`, gồm 11 mã `ID 0–10`). Khi in, tắt chế độ tự co giãn (*Fit to page*) để cạnh mỗi ô vuông đen đạt chuẩn **30 mm × 30 mm**.

2. **Giữ viền trắng tối thiểu 5 mm quanh ô mã**: khi cắt thẻ để sử dụng, chừa lại vùng đệm trắng bao quanh khung đen để thuật toán phát hiện chính xác 4 góc.

3. **Đặt marker phẳng ngang mặt bàn, cách mép tô/đĩa 2–5 cm**: đặt cùng mặt phẳng bàn với đáy món ăn; không kê lên thành tô hay làm cong giấy.

4. **Lấy trọn món ăn và marker trong một khung hình**: giữ góc máy nghiêng nhẹ **15°–35°**, đủ sáng, tránh bóng tay, đũa muỗng hay ánh đèn lóa che khuất mã.

5. **Xác nhận hiệu chuẩn sau khi quét**: khi ảnh `Thước đo tỷ lệ (mm/px)` hiện khung xanh khóa 4 góc (`aruco_marker`), thể tích 3D và khối lượng (g) đã được quy đổi theo kích thước thật; nếu chưa có marker, hệ thống ước lượng theo khẩu phần chuẩn NIN.
            """)

    st.markdown(ui.divider_dot("Mẹo chụp ảnh chuẩn"), unsafe_allow_html=True)
    g1, g2 = st.columns(2, gap="large")
    with g1:
        with st.container(border=True):
            st.markdown("#### ✅ Nên làm")
            st.markdown("""
            - Đặt marker ArUco 30 mm phẳng ngay cạnh tô hoặc đĩa.
            - Chụp đủ sáng, góc nghiêng nhẹ 15°–35° để rõ chiều cao món.
            - Dùng Đa góc chụp (2–6 ảnh) nếu mâm có nhiều món hoặc tô sâu.
            """)
    with g2:
        with st.container(border=True):
            st.markdown("#### ⚠️ Cần tránh")
            st.markdown("""
            - Tránh để bóng tay, đũa muỗng hoặc ánh đèn che mất marker.
            - Tránh chụp sát mép hoặc thẳng đứng 90° quá cao.
            - Nếu thiếu marker, app tự quy đổi theo khẩu phần chuẩn (chỉ tham khảo).
            """)

    st.markdown(ui.divider_dot("Giải thích nhanh tùy chọn"), unsafe_allow_html=True)
    st.markdown("""
| Tùy chọn | Ý nghĩa ngắn gọn |
|---|---|
| **Thông tin thể trạng** | Tính BMI, TDEE, nhu cầu dinh dưỡng ngày và xuất Phiếu PDF |
| **Ngưỡng tin cậy** | Mặc định 30%; tăng lên ≥ 50% khi muốn lọc bớt nhiễu |
| **MobileSAM / SAM2 / FoodSAM** | Mặc định MobileSAM (nhanh nhất); SAM2 & FoodSAM chi tiết hơn |
| **Ensemble** | Kết hợp 2 model YOLO giúp nhận diện ổn định hơn ở mâm nhiều món |
    """)


# ═════════════════════════════════════════════════════════════════════
# APP SHELL
# ═════════════════════════════════════════════════════════════════════
def main():
    _warmup_runtime()
    ui.inject_css()
    st.markdown('<div id="top-section"></div>', unsafe_allow_html=True)
    st.markdown(ui.navbar(), unsafe_allow_html=True)

    render_sidebar()

    st.markdown(ui.hero(), unsafe_allow_html=True)

    tab_health, tab_scan, tab_chat, tab_about, tab_guide = st.tabs(
        ["🧬 Thể trạng", "🍜 Quét món ăn", "💬 Tư vấn dinh dưỡng", "📖 Về mô hình", "📘 Hướng dẫn"])

    with tab_health:
        render_health_tab()
    with tab_scan:
        render_scan_tab()
    with tab_chat:
        render_chat_tab()
    with tab_about:
        render_about_tab()
    with tab_guide:
        render_guide_tab()

    # Nút cuộn lên đầu trang
    st.markdown(f"""
    <a href="#top-section" class="top-button" title="Lên đầu trang">
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 448 512"><path d="M240.971 130.524l194.343 194.343c9.373 9.373 9.373 24.569 0 33.941l-22.667 22.667c-9.357 9.357-24.522 9.375-33.901.04L224 227.495 69.255 381.516c-9.379 9.335-24.544 9.317-33.901-.04l-22.667-22.667c-9.373-9.373-9.373-24.569 0-33.941L207.03 130.525c9.372-9.373 24.568-9.373 33.941-.001z"/></svg>
    </a>
    <script>
    function smoothScroll(event, targetId) {{
        event.preventDefault();
        const targetElement = document.getElementById(targetId);
        if (targetElement) {{
            targetElement.scrollIntoView({{ behavior: 'smooth' }});
        }}
    }}
    </script>
    """, unsafe_allow_html=True)

    st.markdown('<div style="text-align:center; font-size:11px; color: var(--text-faint); '
                'padding: 1.2rem 0 2rem 0;">🍜 FoodDetector — Nhận diện món Việt & '
                'phân tích dinh dưỡng cá nhân hóa · Giá trị dinh dưỡng chỉ mang tính tham khảo</div>',
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
