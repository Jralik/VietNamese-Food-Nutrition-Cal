"""FoodDetector AI — Phiên bản Gradio / Hugging Face Spaces (ZeroGPU + Qwen3.5).

Giữ đồng bộ giao diện tối/hổ phách và toàn bộ tính năng với main.py (Streamlit):
- Thanh điều hướng & Sidebar trạng thái BMI / TDEE / Mục tiêu
- Tab 1: 🧬 Thể trạng + Thước đo BMI + Dự báo 12 tuần + Xuất Phiếu PDF cá nhân
- Tab 2: 🍜 Quét món ăn (1 ảnh & Đa góc chụp Multi-View Median, Ensemble, MobileSAM/SAM2 + Depth)
- Tab 3: 💬 Tư vấn dinh dưỡng (Qwen/Qwen3.5-4B trên ZeroGPU hoặc API Cloud / Ollama / Rule Engine)
- Tab 4: 📖 Về mô hình (Kiến trúc pipeline, VietFood67 68 món, quy trình dữ liệu)
- Tab 5: 📘 Hướng dẫn sử dụng (4 bước ngang gọn + Mẹo chụp ảnh + Giải thích tùy chọn)
"""

try:
    import spaces  # type: ignore  # ZeroGPU requires spaces imported before torch
except ImportError:
    spaces = None

from pathlib import Path
import gradio as gr

import hf_backend as hb
import ui_components as ui


BASE_DIR = Path(__file__).parent
GENERAL_CSS = (BASE_DIR / "assets" / "css" / "general-style.css").read_text(encoding="utf-8")
GRADIO_CSS = (BASE_DIR / "assets" / "css" / "gradio-style.css").read_text(encoding="utf-8")
FULL_CSS = GENERAL_CSS + "\n\n" + GRADIO_CSS
ARUCO_PDF_PATH = str(BASE_DIR / "assets" / "aruco" / "Online ArUco marker sheet generator.pdf")
ARUCO_PNG_PATH = str(BASE_DIR / "assets" / "aruco" / "aruco_marker_sheet_30mm.png")
ARUCO_PREVIEW_PATH = str(BASE_DIR / "assets" / "aruco" / "aruco_preview_grid.png")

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
_, _DEFAULT_TDEE, _ = hb.calculate_daily_energy_target(DEFAULT_PROFILE)
DEFAULT_RDA = hb.compute_rda(DEFAULT_PROFILE, _DEFAULT_TDEE)
INITIAL_STATE = {
    "user_profile": dict(DEFAULT_PROFILE),
    "user_rda": dict(DEFAULT_RDA),
    "last_detected_dishes": None,
    "last_total_nutrition": None,
    "last_nutrition_items": None,
}


def build_demo() -> gr.Blocks:
    (
        _init_sb,
        _init_kpi,
        _init_bmi_macro,
        _init_proj_fig,
        _init_callout,
        _init_pdf_path,
        _,
        _init_state,
    ) = hb.compute_health_dashboard(
        DEFAULT_PROFILE["full_name"],
        DEFAULT_PROFILE["age"],
        "Nữ",
        DEFAULT_PROFILE["weight"],
        DEFAULT_PROFILE["height"],
        "Ít vận động (ngồi văn phòng)",
        "Giữ cân",
        INITIAL_STATE,
        DEFAULT_PROFILE["note"],
    )

    _init_sugs = hb.build_chat_suggestions(_init_state)
    _init_state["chat_suggestions"] = list(_init_sugs)

    with gr.Blocks(title="FoodDetector · Nhận diện món ăn & Dinh dưỡng", fill_width=True) as demo:
        app_state = gr.State(_init_state)

        gr.HTML('<div id="top-section"></div>' + ui.navbar())

        with gr.Row(equal_height=False, elem_classes=["fd-layout-row"]):
            # ── Sidebar trái (đồng bộ st.sidebar trên main.py) ───────────
            with gr.Column(scale=1, min_width=260, elem_classes=["fd-sidebar"]):
                sidebar_box = gr.HTML(_init_sb)
                with gr.Accordion("⚙️ Chế độ AI Tư vấn (Online / Local)", open=False):
                    llm_choice = gr.Dropdown(
                        label="Nguồn AI",
                        choices=[
                            "Tự động",
                            "Qwen3.5-4B (ZeroGPU)",
                            "Hugging Face API",
                            "Gemini",
                            "OpenRouter",
                            "Cerebras",
                            "Cloudflare",
                            "Ollama (Local)",
                            "Rule Engine (Offline)",
                        ],
                        value="Tự động",
                    )
                    llm_status = gr.HTML(
                        ui.status_pill(hb.llm_status_text("Tự động"), ok=True)
                    )

            # ── Nội dung chính bên phải ───────────────────────────────
            with gr.Column(scale=5):
                gr.HTML(ui.hero())

                with gr.Tabs(elem_classes=["fd-tabs"]):
                    # ══════════════════════════════════════════════════
                    # TAB 1: THỂ TRẠNG (tự nhảy trực tiếp, không cần bấm nút)
                    # ══════════════════════════════════════════════════
                    with gr.Tab("🧬 Thể trạng"):
                        gr.HTML(ui.section_header(
                            "🧬 Thể trạng & Mục tiêu dinh dưỡng",
                            "Nhập thông tin của bạn để tính BMI, TDEE, nhu cầu dinh dưỡng hằng ngày và xuất phiếu PDF cá nhân.",
                        ))
                        with gr.Accordion("📘 Mới sử dụng lần đầu? Xem hướng dẫn nhanh 4 bước", open=False):
                            gr.HTML(ui.quickstart_bar_html())
                            gr.Markdown("💡 Xem chi tiết cách chụp ảnh với marker ArUco 30 mm và đọc kết quả ở tab **📘 Hướng dẫn** ở cuối thanh điều hướng.")

                        with gr.Group(elem_classes=["fd-panel"]):
                            with gr.Row(elem_classes=["fd-profile-row-1"]):
                                name_in = gr.Textbox(
                                    label="Họ và tên",
                                    value="",
                                    placeholder="VD: Nguyễn Văn A (hiển thị trên phiếu PDF)",
                                    scale=3,
                                )
                                age_in = gr.Number(
                                    label="Tuổi",
                                    value=25,
                                    minimum=1,
                                    maximum=120,
                                    step=1,
                                    precision=0,
                                    scale=1,
                                )
                                sex_in = gr.Dropdown(
                                    label="Giới tính",
                                    choices=["Nam", "Nữ"],
                                    value="Nữ",
                                    scale=2,
                                )
                            with gr.Row(elem_classes=["fd-profile-row-2"]):
                                height_in = gr.Number(
                                    label="Chiều cao (cm)",
                                    value=170.0,
                                    minimum=50.0,
                                    maximum=250.0,
                                    step=0.5,
                                    scale=2,
                                )
                                weight_in = gr.Number(
                                    label="Cân nặng (kg)",
                                    value=65.0,
                                    minimum=1.0,
                                    maximum=300.0,
                                    step=0.5,
                                    scale=2,
                                )
                                act_in = gr.Dropdown(
                                    label="Mức độ vận động",
                                    choices=list(hb.ACTIVITY_MAP.keys()),
                                    value="Ít vận động (ngồi văn phòng)",
                                    scale=3,
                                )
                                goal_in = gr.Dropdown(
                                    label="Mục tiêu sức khỏe",
                                    choices=list(hb.GOAL_MAP.keys()),
                                    value="Giữ cân",
                                    scale=2,
                                )
                            note_in = gr.Textbox(
                                label="Ghi chú chế độ ăn / tình trạng sức khỏe (không bắt buộc)",
                                value="",
                                placeholder="VD: Ít ăn mặn, tập gym 3 buổi/tuần...",
                            )

                        gr.HTML(ui.divider_dot("Chỉ số của bạn"))
                        health_kpi_html = gr.HTML(_init_kpi)

                        with gr.Row(equal_height=False, elem_classes=["fd-layout-row"]):
                            with gr.Column(scale=1):
                                health_bmi_macro_html = gr.HTML(_init_bmi_macro)
                            with gr.Column(scale=1):
                                with gr.Group(elem_classes=["fd-panel"]):
                                    gr.HTML(
                                        '<div class="section-title">📈 Dự báo cân nặng 12 tuần</div>'
                                        '<div class="section-sub" style="margin-bottom:6px;">Nếu duy trì mức thặng hụt/thặng dư calo của mục tiêu hiện tại (±500 kcal/ngày ≈ ±0.45 kg/tuần)</div>'
                                    )
                                    health_proj_plot = gr.Plot(_init_proj_fig, show_label=False, container=False)

                        gr.HTML(ui.divider_dot("Xuất phiếu thông tin dinh dưỡng"))
                        with gr.Group(elem_classes=["fd-panel"]):
                            pdf_callout_html = gr.HTML(_init_callout)
                            pdf_download_btn = gr.DownloadButton(
                                "📥 Xuất Phiếu Thông Tin Dinh Dưỡng (PDF)",
                                value=_init_pdf_path,
                                variant="primary",
                            )

                    # ══════════════════════════════════════════════════
                    # TAB 2: QUÉT MÓN ĂN
                    # ══════════════════════════════════════════════════
                    with gr.Tab("🍜 Quét món ăn"):
                        gr.HTML(ui.section_header(
                            "🍜 Quét món ăn",
                            "Tải ảnh món ăn (ảnh đơn hoặc đa góc chụp) từ thiết bị của bạn để nhận diện và phân tích dinh dưỡng.",
                        ))

                        with gr.Group(elem_classes=["fd-panel"]):
                            with gr.Row(elem_classes=["fd-split-row"]):
                                with gr.Column(scale=1):
                                    conf_slider = gr.Slider(label="Ngưỡng tin cậy (confidence threshold)", minimum=10, maximum=100, value=30, step=1)
                                    ensemble_chk = gr.Checkbox(label="🤝 Bật Ensemble (YOLOv10b + YOLO26m ONNX)", value=False)
                                with gr.Column(scale=1):
                                    seg_radio = gr.Dropdown(
                                        label="Backend phân đoạn (ước lượng khẩu phần)",
                                        choices=[
                                            "MobileSAM — TinyViT box-prompted, nhanh nhất ★ mặc định",
                                            "SAM2 — Hiera-Small box-prompted",
                                        ],
                                        value="MobileSAM — TinyViT box-prompted, nhanh nhất ★ mặc định",
                                    )
                                    with gr.Row(elem_classes=["fd-pair-row"]):
                                        with gr.Accordion("🚩 Ngưỡng tin cậy", open=False):
                                            gr.Markdown("- **≥ 50%**: chính xác cao, ít báo nhầm.\n- **< 50%**: độ bao phủ cao hơn cho mâm nhiều món nhỏ.")
                                        with gr.Accordion("🚦 Màu dinh dưỡng", open=False):
                                            gr.HTML(ui.traffic_legend_html())

                        gr.HTML(ui.divider_dot("Chọn chế độ quét ảnh"))

                        with gr.Tabs(elem_classes=["fd-subtabs"]):
                            # ── Chế độ 1: Tải 1 ảnh (tự quét ngay khi tải ảnh lên) ───
                            with gr.Tab("📁 Tải ảnh lên"):
                                with gr.Accordion("📖 Hướng dẫn: tải ảnh lên", open=False):
                                    gr.Markdown(
                                        "- Tải ảnh món ăn từ máy (**PNG/JPG/JPEG**) — đủ sáng, hơi nghiêng **15°–35°**.\n"
                                        "- Đặt **marker ArUco 30 mm** bên cạnh tô/đĩa để đo khối lượng thực tế (gam); nếu thiếu marker hệ thống dùng **khẩu phần chuẩn**."
                                    )
                                single_img_in = gr.Image(label="Chọn ảnh món ăn (tự động phân tích ngay khi tải lên)", type="pil", height=360)
                                single_scan_btn = gr.Button("🔍 Quét lại với thiết lập hiện tại", variant="secondary")

                                single_annot_out = gr.Image(label="📸 Ảnh đã nhận diện", interactive=False, height=400)
                                single_kpi_out = gr.HTML()
                                single_vis_gallery = gr.Gallery(
                                    label="🔬 Phân tích 3D (Phân đoạn · Chiều sâu · Thước đo)",
                                    columns=3,
                                    height="auto",
                                    elem_classes=["fd-gallery-expanded"],
                                )

                                with gr.Row(elem_classes=["fd-split-row"]):
                                    with gr.Column(scale=1):
                                        with gr.Group(elem_classes=["fd-panel"]):
                                            gr.HTML('<div class="section-title">🍩 Tỷ lệ macro bữa ăn</div>')
                                            single_donut_plot = gr.Plot(show_label=False, container=False)
                                    with gr.Column(scale=1):
                                        with gr.Group(elem_classes=["fd-panel"]):
                                            gr.HTML('<div class="section-title">🎯 So với nhu cầu hằng ngày</div>')
                                            single_rda_html = gr.HTML()

                                gr.HTML('<div class="section-title">📋 Bảng dinh dưỡng chi tiết</div>')
                                single_df_out = gr.Dataframe(interactive=False, wrap=True)
                                gr.HTML('<div class="section-title">🍽️ Chi tiết từng món & Đèn giao thông</div>')
                                single_cards_html = gr.HTML()

                                with gr.Row(elem_classes=["fd-dl-3row"]):
                                    dl_jpg = gr.DownloadButton("📷 Ảnh dự đoán (JPG)")
                                    dl_csv = gr.DownloadButton("📊 Kết quả dự đoán (CSV)")
                                    dl_json = gr.DownloadButton("🧾 Dữ liệu đầy đủ (JSON)")

                                single_advice_md = gr.Markdown()

                            # ── Chế độ 2: Đa góc chụp ─────────────────
                            with gr.Tab("📐 Đa góc chụp (Multi-View)"):
                                with gr.Accordion("📖 Hướng dẫn: phân tích đa góc chụp (Multi-View Median)", open=False):
                                    gr.Markdown(
                                        "- Tải lên **2–5 ảnh** của **cùng một bữa ăn** (có đặt marker ArUco 30 mm) chụp ở các góc nghiêng khác nhau.\n"
                                        "- Hệ thống gộp **trung vị 0 tham số** và lọc bỏ phát hiện nhiễu đơn góc."
                                    )
                                mv_files_in = gr.File(
                                    label="Chọn 2–12 ảnh từ các góc chụp khác nhau (1–6 ảnh hiện đủ, ≥7 ảnh có thanh trượt gọn)",
                                    file_count="multiple",
                                    file_types=["image"],
                                )
                                mv_scan_btn = gr.Button("🔍 Phân tích đa góc chụp (Multi-View Median)", variant="primary")
                                mv_gallery_out = gr.Gallery(
                                    label="📸 Ảnh nhận diện theo từng góc chụp",
                                    columns=3,
                                    height="auto",
                                    elem_classes=["fd-gallery-expanded"],
                                )
                                mv_kpi_out = gr.HTML()
                                gr.HTML('<div class="section-title">🍽️ Chi tiết từng món (Trung vị đa góc)</div>')
                                mv_cons_df = gr.Dataframe(interactive=False, wrap=True)
                                with gr.Accordion("📊 Đối chiếu chi tiết từng góc chụp", open=False):
                                    mv_views_df = gr.Dataframe(interactive=False, wrap=True)
                                mv_json_dl = gr.DownloadButton("🧾 Tải báo cáo Multi-View (JSON)")
                                mv_advice_md = gr.Markdown()

                    # ══════════════════════════════════════════════════
                    # TAB 3: TƯ VẤN DINH DƯỠNG
                    # ══════════════════════════════════════════════════
                    with gr.Tab("💬 Tư vấn dinh dưỡng"):
                        gr.HTML(ui.section_header(
                            "💬 Tư vấn Dinh dưỡng",
                            "Hỏi về calo, tỷ lệ dinh dưỡng, thực đơn món Việt dựa trên bữa ăn vừa quét và thể trạng của bạn.",
                        ))

                        chat_hero_box = gr.HTML(hb.chat_context_banner_html(_init_state))
                        with gr.Row(elem_classes=["fd-chat-toolbar"]):
                            clear_chat_btn = gr.Button(
                                "🗑️ Xóa hội thoại",
                                size="sm",
                                variant="secondary",
                                elem_classes=["fd-clear-chat-btn"],
                            )
                        chatbot = gr.Chatbot(label="Hội thoại dinh dưỡng", height=430, elem_classes=["fd-chatbot"])

                        gr.Markdown("**💡 Câu hỏi gợi ý (tự động cập nhật theo món vừa quét & mục tiêu ngày):**")
                        with gr.Row(elem_classes=["fd-sug-row"]):
                            sug_btn_1 = gr.Button(_init_sugs[0], elem_classes=["fd-sug-btn"])
                            sug_btn_2 = gr.Button(_init_sugs[1], elem_classes=["fd-sug-btn"])
                            sug_btn_3 = gr.Button(_init_sugs[2], elem_classes=["fd-sug-btn"])
                            sug_btn_4 = gr.Button(_init_sugs[3], elem_classes=["fd-sug-btn"])

                        with gr.Row(elem_classes=["fd-chat-input-row"]):
                            chat_txt = gr.Textbox(
                                placeholder="Hỏi tôi bất cứ điều gì về dinh dưỡng món Việt...",
                                show_label=False,
                                scale=5,
                            )
                            chat_send_btn = gr.Button("Gửi câu hỏi", variant="primary", scale=1)

                    # ══════════════════════════════════════════════════
                    # TAB 4: VỀ MÔ HÌNH
                    # ══════════════════════════════════════════════════
                    with gr.Tab("📖 Về mô hình"):
                        gr.HTML(ui.section_header(
                            "📖 Về FoodDetector",
                            "Hệ thống nhận diện món ăn Việt Nam và phân tích dinh dưỡng tự động.",
                        ))
                        gr.HTML("""
                        <div class="about-callout">
                            <p><b>🍜 FoodDetector</b> kết hợp thị giác máy tính (nhận diện, phân đoạn, ước lượng chiều sâu 3D)
                            với dữ liệu dinh dưỡng chuẩn quốc gia (Viện Dinh dưỡng — NIN) để phân tích dinh dưỡng bữa ăn Việt Nam theo thời gian thực.</p>
                            <p>Phiên bản triển khai trên <b>Hugging Face Spaces (Gradio + ZeroGPU)</b> hỗ trợ trực tiếp <b>Qwen3.5-4B</b>,
                            cùng cấu hình dự phòng qua HF Inference API / Gemini / OpenRouter / Cerebras / Cloudflare.</p>
                        </div>
                        """)
                        gr.HTML(ui.divider_dot("Kiến trúc xử lý 4 bước"))
                        gr.HTML(ui.pipeline_steps())
                        with gr.Accordion("📋 Xem danh sách đầy đủ 68 lớp món ăn (VietFood67)", open=False):
                            gr.Dataframe(value=hb.about_class_table_df(), interactive=False)
                        gr.HTML(ui.divider_dot("Quy trình xây dựng dữ liệu"))
                        gr.HTML("""
                        <div class="fd-grid-3">
                            <div class="info-card">
                                <div class="info-card-title">🔍 Thu thập dữ liệu</div>
                                <p>Ảnh đa dạng góc chụp từ Google, Facebook, ShopeeFood, khung hình trích xuất từ YouTube/Shorts và ảnh chụp thực tế.</p>
                            </div>
                            <div class="info-card">
                                <div class="info-card-title">✍️ Gán nhãn dữ liệu</div>
                                <p>Gán nhãn bounding box trên Roboflow, kết hợp huấn luyện trước YOLOv10m, Auto Label và rà soát thủ công.</p>
                            </div>
                            <div class="info-card">
                                <div class="info-card-title">⚙️ Tăng cường dữ liệu</div>
                                <p>Áp dụng cắt bbox (zoom 5–20%), lật dọc, chỉnh sáng (±15%) và Mosaic, nâng quy mô lên 123,644 ảnh huấn luyện.</p>
                            </div>
                        </div>
                        """)

                    # ══════════════════════════════════════════════════
                    # TAB 5: HƯỚNG DẪN (CUỐI THANH ĐIỀU HƯỚNG) + ARUCO MARKER 30MM
                    # ══════════════════════════════════════════════════
                    with gr.Tab("📘 Hướng dẫn"):
                        gr.HTML(ui.section_header(
                            "📘 Hướng dẫn sử dụng & Marker ArUco 30 mm",
                            "Hướng dẫn 4 bước sử dụng, tệp Marker ArUco chuẩn 30 mm (PDF/PNG) và quy tắc chụp ảnh để đo khối lượng thực tế.",
                        ))
                        gr.HTML(ui.user_guide_cards())

                        gr.HTML(ui.divider_dot("Tài liệu & Hướng dẫn sử dụng Marker ArUco 30 mm"))
                        with gr.Group(elem_classes=["fd-panel"]):
                            with gr.Row(elem_classes=["fd-aruco-row"]):
                                with gr.Column(scale=1, elem_classes=["fd-aruco-col-left"]):
                                    gr.HTML('<div class="aruco-preview-header">Mẫu ArUco Marker 30 mm (DICT_ARUCO_ORIGINAL · ID 0–10)</div>')
                                    with gr.Group(elem_classes=["aruco-preview-frame"]):
                                        gr.Image(
                                            value=ARUCO_PREVIEW_PATH if Path(ARUCO_PREVIEW_PATH).exists() else (ARUCO_PNG_PATH if Path(ARUCO_PNG_PATH).exists() else None),
                                            show_label=False,
                                            container=False,
                                            interactive=False,
                                            buttons=[],
                                            elem_classes=["aruco-sheet-preview"],
                                        )
                                    with gr.Row(elem_classes=["fd-btn-pair"]):
                                        gr.DownloadButton(
                                            "📥 Tải file Marker (PDF)",
                                            value=ARUCO_PDF_PATH if Path(ARUCO_PDF_PATH).exists() else None,
                                            variant="primary",
                                        )
                                        gr.DownloadButton(
                                            "🖼️ Tải ảnh Marker (PNG)",
                                            value=ARUCO_PNG_PATH if Path(ARUCO_PNG_PATH).exists() else None,
                                            variant="secondary",
                                        )
                                with gr.Column(scale=1, elem_classes=["fd-aruco-col-right"]):
                                    gr.Markdown(
                                        "#### 📐 Hướng dẫn sử dụng Marker ArUco 30 mm\n"
                                        "1. **In đúng tỷ lệ 100% (`Actual size`)**: tải file PDF hoặc PNG bên cạnh "
                                        "(bộ `DICT_ARUCO_ORIGINAL`, gồm 11 mã `ID 0–10`). Khi in, tắt chế độ tự co giãn "
                                        "(*Fit to page*) để mỗi ô vuông đen đạt chuẩn **30 mm × 30 mm**.\n"
                                        "2. **Giữ viền trắng tối thiểu 5 mm quanh ô mã**: khi cắt thẻ để sử dụng, "
                                        "chừa lại vùng đệm trắng bao quanh khung đen để thuật toán phát hiện chính xác 4 góc.\n"
                                        "3. **Đặt marker phẳng ngang mặt bàn, cách mép tô/đĩa 2–5 cm**: "
                                        "đặt cùng mặt phẳng bàn với đáy món ăn; không kê lên thành tô hay làm cong giấy.\n"
                                        "4. **Lấy trọn món ăn và marker trong một khung hình**: "
                                        "giữ góc máy nghiêng nhẹ **15°–35°**, đủ sáng, tránh bóng tay, đũa muỗng hay ánh đèn lóa che khuất mã.\n"
                                        "5. **Xác nhận hiệu chuẩn sau khi quét**: khi ảnh `Thước đo tỷ lệ (mm/px)` "
                                        "hiện khung xanh khóa 4 góc (`aruco_marker`), thể tích 3D và khối lượng (g) "
                                        "đã được quy đổi theo kích thước thật; nếu chưa có marker, hệ thống ước lượng theo khẩu phần chuẩn NIN.",
                                        elem_classes=["aruco-guide-md"],
                                    )

                        gr.HTML(ui.divider_dot("Mẹo chụp ảnh chuẩn"))
                        with gr.Row(elem_classes=["fd-split-row"]):
                            with gr.Column(scale=1):
                                with gr.Group(elem_classes=["fd-panel"]):
                                    gr.Markdown(
                                        "#### ✅ Nên làm\n"
                                        "- Đặt marker ArUco 30 mm phẳng ngay cạnh tô hoặc đĩa.\n"
                                        "- Chụp đủ sáng, góc nghiêng nhẹ 15°–35° để rõ chiều cao món.\n"
                                        "- Dùng **Đa góc chụp (2–6 ảnh)** nếu mâm nhiều món hoặc tô sâu để gộp trung vị chính xác hơn."
                                    )
                            with gr.Column(scale=1):
                                with gr.Group(elem_classes=["fd-panel"]):
                                    gr.Markdown(
                                        "#### ⚠️ Cần tránh\n"
                                        "- Tránh để bóng tay, đũa muỗng hoặc ánh đèn che mất marker.\n"
                                        "- Tránh uốn cong giấy marker hoặc in sai tỷ lệ 100%.\n"
                                        "- Nếu thiếu marker, app tự quy đổi theo khẩu phần chuẩn (chỉ tham khảo)."
                                    )
                        gr.HTML(ui.divider_dot("Giải thích nhanh tùy chọn"))
                        gr.Markdown(
                            "| Tùy chọn | Ý nghĩa ngắn gọn |\n"
                            "|---|---|\n"
                            "| **Thông tin thể trạng** | Tính BMI, TDEE, nhu cầu dinh dưỡng ngày và xuất Phiếu PDF |\n"
                            "| **Ngưỡng tin cậy** | Mặc định 30%; tăng lên ≥ 50% khi muốn lọc bớt nhiễu |\n"
                            "| **MobileSAM / SAM2** | Mặc định MobileSAM (nhanh nhất); SAM2 phân đoạn chi tiết hơn |\n"
                            "| **Ensemble** | Kết hợp 2 model YOLO giúp nhận diện ổn định hơn ở mâm nhiều món |"
                        )

        # ── Event Wiring ───────────────────────────────────────────────
        llm_choice.change(
            fn=lambda ch: ui.status_pill(hb.llm_status_text(ch), ok=True),
            inputs=[llm_choice],
            outputs=[llm_status],
            queue=False,
            show_progress="hidden",
        )

        profile_inputs = [name_in, age_in, sex_in, weight_in, height_in, act_in, goal_in, note_in, app_state]
        _chat_sync_outputs = [chat_hero_box, sug_btn_1, sug_btn_2, sug_btn_3, sug_btn_4]
        live_outputs = [
            sidebar_box, health_kpi_html, health_bmi_macro_html, health_proj_plot,
            pdf_callout_html, app_state, *_chat_sync_outputs,
        ]
        all_profile_outputs = [
            sidebar_box, health_kpi_html, health_bmi_macro_html, health_proj_plot,
            pdf_callout_html, pdf_download_btn, app_state, *_chat_sync_outputs,
        ]

        # Đồng bộ toàn bộ chỉ số & PDF ngay khi trang tải xong (API /compute_health_dashboard vẫn khả dụng)
        def _load_health_and_pdf(full_name, age, sex_label, weight, height, activity_label, goal_label, user_note, state):
            sb_h, kpi_h, bmi_m, pfig, call_h, pdf_p, _, new_st = hb.compute_health_dashboard(
                full_name, age, sex_label, weight, height, activity_label, goal_label, state, user_note=user_note
            )
            return sb_h, kpi_h, bmi_m, pfig, call_h, pdf_p, new_st, *hb.chat_ui_updates(new_st)

        def _live_health_with_chat(full_name, age, sex_label, weight, height, activity_label, goal_label, user_note, state):
            sb_h, kpi_h, bmi_m, pfig, call_h, new_st = hb.compute_health_live(
                full_name, age, sex_label, weight, height, activity_label, goal_label, user_note, state
            )
            return sb_h, kpi_h, bmi_m, pfig, call_h, new_st, *hb.chat_ui_updates(new_st)

        demo.load(
            fn=_load_health_and_pdf,
            inputs=profile_inputs,
            outputs=all_profile_outputs,
            queue=False,
            show_progress="hidden",
            api_name="compute_health_dashboard",
        )

        # Tự động cập nhật ngay lập tức khi gõ hoặc đổi lựa chọn (giống hệt Streamlit)
        for _comp in (name_in, age_in, weight_in, height_in, note_in):
            _comp.input(
                fn=_live_health_with_chat,
                inputs=profile_inputs,
                outputs=live_outputs,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
            _comp.change(
                fn=_live_health_with_chat,
                inputs=profile_inputs,
                outputs=live_outputs,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
            _comp.change(
                fn=hb.compute_health_pdf,
                inputs=profile_inputs,
                outputs=[pdf_download_btn],
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        for _sel in (sex_in, act_in, goal_in):
            _sel.change(
                fn=_live_health_with_chat,
                inputs=profile_inputs,
                outputs=live_outputs,
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )
            _sel.change(
                fn=hb.compute_health_pdf,
                inputs=profile_inputs,
                outputs=[pdf_download_btn],
                queue=False,
                show_progress="hidden",
                api_visibility="private",
            )

        _single_inputs = [single_img_in, conf_slider, ensemble_chk, seg_radio, llm_choice, app_state]
        _single_outputs = [
            single_annot_out, single_vis_gallery, single_kpi_out,
            single_donut_plot, single_rda_html, single_df_out, single_cards_html,
            dl_jpg, dl_csv, dl_json, single_advice_md, app_state, *_chat_sync_outputs,
        ]
        # Tự động quét ngay khi người dùng tải ảnh lên (giống st.file_uploader ở localhost)
        single_img_in.upload(
            fn=hb.run_single_scan,
            inputs=_single_inputs,
            outputs=_single_outputs,
            api_visibility="private",
        )
        single_img_in.clear(
            fn=hb.clear_single_scan,
            inputs=[app_state],
            outputs=_single_outputs,
            queue=False,
            show_progress="hidden",
            api_visibility="private",
        )
        single_scan_btn.click(
            fn=hb.run_single_scan,
            inputs=_single_inputs,
            outputs=_single_outputs,
            api_name="run_single_scan",
        )

        mv_scan_btn.click(
            fn=hb.run_multiview_scan,
            inputs=[mv_files_in, conf_slider, ensemble_chk, seg_radio, llm_choice, app_state],
            outputs=[
                mv_gallery_out, mv_kpi_out, mv_cons_df, mv_views_df, mv_json_dl,
                mv_advice_md, app_state, *_chat_sync_outputs,
            ],
        )

        chat_send_btn.click(fn=hb.chat_reply, inputs=[chat_txt, chatbot, llm_choice, app_state], outputs=[chatbot, chat_txt])
        chat_txt.submit(fn=hb.chat_reply, inputs=[chat_txt, chatbot, llm_choice, app_state], outputs=[chatbot, chat_txt])
        clear_chat_btn.click(fn=lambda st: ([], "", hb.chat_context_banner_html(st)), inputs=[app_state], outputs=[chatbot, chat_txt, chat_hero_box])

        for idx, sb in enumerate((sug_btn_1, sug_btn_2, sug_btn_3, sug_btn_4), start=1):
            def _make_sug_handler(sug_idx: int):
                def _ask(history, llm_sel, state):
                    sugs = (state or {}).get("chat_suggestions") or hb.build_chat_suggestions(state)
                    q = sugs[sug_idx] if sug_idx < len(sugs) else sugs[0]
                    return hb.chat_reply(q, history, llm_sel, state)
                return _ask

            sb.click(
                fn=_make_sug_handler(idx - 1),
                inputs=[chatbot, llm_choice, app_state],
                outputs=[chatbot, chat_txt],
                api_name=f"ask_suggestion_{idx}",
            )

    return demo


DARK_HEAD_HTML = """
<meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=5.0, viewport-fit=cover">
<meta name="color-scheme" content="dark">
<style id="fd-shell-style">
html, body, gradio-app, .gradio-container,
.gradio-container > .main, .gradio-container .main > .wrap, .gradio-container .contain {
    max-width: 100% !important;
    width: 100% !important;
    color-scheme: dark !important;
}
html, body, gradio-app {
    margin: 0 !important;
    padding: 0 !important;
    min-height: 100vh !important;
    background: #110E0A !important;
}
.gradio-container {
    margin: 0 !important;
    padding: 66px 24px 28px 24px !important;
    box-sizing: border-box !important;
    background:
        radial-gradient(ellipse 75% 38% at 50% -6%, rgba(254, 197, 28, 0.085), transparent 65%),
        radial-gradient(ellipse 45% 30% at 92% 18%, rgba(255, 138, 61, 0.055), transparent 60%),
        #110E0A !important;
}
@media (max-width: 899px) {
    .gradio-container {
        overflow-x: clip !important;
        padding: 60px 12px 24px 12px !important;
    }
    .gradio-container > .main,
    .gradio-container .main > .wrap,
    .gradio-container .contain {
        padding-left: 0 !important;
        padding-right: 0 !important;
    }
}
@media (max-width: 640px) {
    .gradio-container {
        padding: 58px 8px 20px 8px !important;
    }
}
</style>
<script>
(function () {
    var applyDark = function () {
        document.documentElement.classList.add("dark");
        if (document.body) {
            document.body.classList.add("dark");
        }
    };
    applyDark();
    document.addEventListener("DOMContentLoaded", applyDark);
})();
</script>
"""


def build_theme() -> gr.themes.Base:
    return gr.themes.Base(primary_hue="amber", neutral_hue="stone").set(
        body_background_fill="#110E0A",
        body_background_fill_dark="#110E0A",
        body_text_color="#FAF5EE",
        body_text_color_dark="#FAF5EE",
        body_text_color_subdued="#B8AC9B",
        body_text_color_subdued_dark="#B8AC9B",
        background_fill_primary="#110E0A",
        background_fill_primary_dark="#110E0A",
        background_fill_secondary="#18140F",
        background_fill_secondary_dark="#18140F",
        border_color_primary="rgba(255, 245, 230, 0.12)",
        border_color_primary_dark="rgba(255, 245, 230, 0.12)",
        border_color_accent="#FEC51C",
        border_color_accent_dark="#FEC51C",
        border_color_accent_subdued="rgba(254, 197, 28, 0.32)",
        border_color_accent_subdued_dark="rgba(254, 197, 28, 0.32)",
        block_background_fill="transparent",
        block_background_fill_dark="transparent",
        block_border_color="transparent",
        block_border_color_dark="transparent",
        block_border_width="0px",
        block_border_width_dark="0px",
        block_shadow="none",
        block_shadow_dark="none",
        block_padding="0px",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_border_width="0px",
        block_label_border_width_dark="0px",
        block_label_padding="0px 0px 4px 0px",
        block_label_text_color="#B8AC9B",
        block_label_text_color_dark="#B8AC9B",
        block_title_text_color="#FAF5EE",
        block_title_text_color_dark="#FAF5EE",
        form_gap_width="12px",
        layout_gap="14px",
        panel_background_fill="#18140F",
        panel_background_fill_dark="#18140F",
        panel_border_color="rgba(255, 245, 230, 0.08)",
        panel_border_color_dark="rgba(255, 245, 230, 0.08)",
        input_background_fill="#1F1A14",
        input_background_fill_dark="#1F1A14",
        input_background_fill_focus="#262018",
        input_background_fill_focus_dark="#262018",
        input_background_fill_hover="#262018",
        input_background_fill_hover_dark="#262018",
        input_border_color="rgba(255, 245, 230, 0.14)",
        input_border_color_dark="rgba(255, 245, 230, 0.14)",
        input_border_color_focus="#FEC51C",
        input_border_color_focus_dark="#FEC51C",
        input_border_width="1px",
        input_border_width_dark="1px",
        input_shadow="none",
        input_shadow_dark="none",
        shadow_drop="none",
        input_placeholder_color="#7D7264",
        input_placeholder_color_dark="#7D7264",
        checkbox_background_color="#1F1A14",
        checkbox_background_color_dark="#1F1A14",
        checkbox_background_color_selected="#FEC51C",
        checkbox_background_color_selected_dark="#FEC51C",
        checkbox_label_background_fill="#1F1A14",
        checkbox_label_background_fill_dark="#1F1A14",
        checkbox_label_background_fill_hover="#262018",
        checkbox_label_background_fill_hover_dark="#262018",
        checkbox_label_background_fill_selected="rgba(254, 197, 28, 0.14)",
        checkbox_label_background_fill_selected_dark="rgba(254, 197, 28, 0.14)",
        checkbox_label_text_color="#FAF5EE",
        checkbox_label_text_color_dark="#FAF5EE",
        checkbox_label_text_color_selected="#FEC51C",
        checkbox_label_text_color_selected_dark="#FEC51C",
        color_accent="#FEC51C",
        color_accent_soft="rgba(254, 197, 28, 0.14)",
        color_accent_soft_dark="rgba(254, 197, 28, 0.14)",
        slider_color="#FEC51C",
        slider_color_dark="#FEC51C",
        table_even_background_fill="#18140F",
        table_even_background_fill_dark="#18140F",
        table_odd_background_fill="#1F1A14",
        table_odd_background_fill_dark="#1F1A14",
        table_border_color="rgba(255, 245, 230, 0.08)",
        table_border_color_dark="rgba(255, 245, 230, 0.08)",
        table_text_color="#FAF5EE",
        table_text_color_dark="#FAF5EE",
        button_primary_background_fill="linear-gradient(135deg, #FEC51C 0%, #FF8A3D 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #FEC51C 0%, #FF8A3D 100%)",
        button_primary_text_color="#14110C",
        button_primary_text_color_dark="#14110C",
        button_secondary_background_fill="#1F1A14",
        button_secondary_background_fill_dark="#1F1A14",
        button_secondary_text_color="#FAF5EE",
        button_secondary_text_color_dark="#FAF5EE",
    )


if __name__ == "__main__":
    hb.start_background_warmup()
    app = build_demo()
    app.launch(
        css=FULL_CSS,
        theme=build_theme(),
        head=DARK_HEAD_HTML,
        ssr_mode=False,
    )
