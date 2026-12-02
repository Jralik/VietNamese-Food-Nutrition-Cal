"""Thư viện component UI dùng chung cho FoodDetector AI.

Tất cả HTML/CSS trình bày (KPI card, gauge, progress, chip traffic-light,
card món ăn, hero, navbar, biểu đồ) được tập trung ở đây để không lặp lại
trong main.py / utils.py. Không chứa logic nhận diện hay AI.
"""
import base64
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

ASSET_DIR = Path(__file__).parent / "assets"
CSS_PATH = ASSET_DIR / "css" / "general-style.css"
IMG_DIR = ASSET_DIR / "img"
DEMO_DIR = ASSET_DIR / "demo"

GITHUB_URL = "https://github.com/Jralik/VietNamese-Food-Nutrition-Cal"

MEDICAL_DISCLAIMER = (
    "⚠️ Thông tin dinh dưỡng và khối lượng ước lượng chỉ mang tính THAM KHẢO — không thay thế "
    "chẩn đoán hay tư vấn của bác sĩ/chuyên gia dinh dưỡng. Sai số khối lượng theo benchmark frozen: "
    "MAPE ≈ 45% trên 54 ảnh thật và thay đổi mạnh theo món (xem results/frozen_numbers.md). "
    "Không dùng cho chế độ ăn trị liệu."
)


def render_medical_disclaimer(context: str = ""):
    """Cảnh báo y tế cố định — hiển thị ở sidebar và dưới các vùng kết quả."""
    prefix = f"**{context}** · " if context else ""
    st.caption(f"{prefix}{MEDICAL_DISCLAIMER}")

# Nhãn tiếng Việt cho các chất dinh dưỡng
VI_NUTRIENT = {
    "Calories": "Calo",
    "Protein": "Protein",
    "Carbs": "Carb",
    "Fat": "Chất béo",
    "Saturates": "Bão hòa",
    "Sugar": "Đường",
    "Salt": "Muối",
}

VI_LEVEL = {"Low": "Thấp", "Medium": "Vừa", "High": "Cao"}

UNIT = {"Calories": "kcal"}


def img_to_base64(img_path) -> str:
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _compact(html: str) -> str:
    """Gộp toàn bộ whitespace thành một dòng.

    Markdown của Streamlit kết thúc HTML block ở dòng trắng và biến dòng thụt
    đầu dòng >= 4 dấu cách thành code block, nên mọi HTML fragment phải là
    một dòng liền (không chứa <style>/<script> nên an toàn).
    """
    return " ".join(html.split())


def inject_css():
    """Nạp toàn bộ design system (general-style.css) vào app."""
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


# ── Top navbar ────────────────────────────────────────────────────────
def navbar():
    return _compact(f"""
    <div class="top-navbar">
        <a class="navbar-brand" href="#top-section" target="_self">
            <span class="brand-badge">🍜</span>
            <span class="brand-name">Food<b>Detector</b></span>
        </a>
        <div class="navbar-right">
            <span class="navbar-status"><span class="nav-dot"></span>VietFood67 · Sẵn sàng</span>
            <a class="navbar-pill" href="{GITHUB_URL}" target="_blank">
                <svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"/></svg>
                <span class="pill-text">GitHub</span>
            </a>
        </div>
    </div>
    """)


def status_pill(text: str, ok: bool = True) -> str:
    """Pill trạng thái nhỏ gọn cho sidebar hoặc thanh trạng thái."""
    cls = "ok" if ok else "warn"
    return _compact(f"""
    <div class="status-pill {cls}">
        <span class="status-dot"></span>
        <span>{text}</span>
    </div>
    """)


def pipeline_steps() -> str:
    """4 thẻ mô tả kiến trúc xử lý của hệ thống trong tab Về mô hình."""
    steps = [
        ("BƯỚC 01", "🔍 Nhận diện món ăn", "YOLOv26 / Ensemble fine-tuned trên 68 lớp của bộ dữ liệu VietFood67."),
        ("BƯỚC 02", "✂️ Phân đoạn vùng món", "MobileSAM / SAM 2 / FoodSAM tách chính xác đường viền từng món và nguyên liệu."),
        ("BƯỚC 03", "📐 Chiều sâu & Thể tích", "Depth Anything V2 + chuẩn tỉ lệ ArUco 30 mm tính thể tích 3D và khối lượng (g)."),
        ("BƯỚC 04", "🥗 Dinh dưỡng & Tư vấn", "Quy đổi dinh dưỡng theo khối lượng thật, đối chiếu RNI 2016/TDEE và gợi ý khẩu phần."),
    ]
    cards = "".join(
        f'<div class="pipeline-step">'
        f'<span class="pipeline-num">{num}</span>'
        f'<div class="pipeline-title">{title}</div>'
        f'<div class="pipeline-desc">{desc}</div>'
        f'</div>'
        for num, title, desc in steps
    )
    return _compact(f'<div class="pipeline-grid">{cards}</div>')


def chat_empty_hero() -> str:
    """Khung chào mừng gọn đẹp khi hội thoại trống."""
    return _compact("""
    <div class="chat-empty-hero">
        <div class="chat-empty-icon">🥗</div>
        <div class="chat-empty-title">Tư vấn Dinh dưỡng Bữa Ăn</div>
        <div class="chat-empty-sub">
            Hỏi về calo, protein, thực đơn cân đối hoặc phân tích trực tiếp bữa ăn bạn vừa quét.
            Chọn nhanh một câu hỏi gợi ý bên dưới hoặc nhập câu hỏi của riêng bạn.
        </div>
    </div>
    """)


# ── Hero banner ───────────────────────────────────────────────────────
def hero(banner="bg-about-cuisine.png", eyebrow="Nhận diện món ăn & đo lường dinh dưỡng 3D",
         title='Bữa ăn Việt của bạn, <span class="grad">đo lường chính xác</span>',
         subtitle="Quét ảnh món ăn để nhận diện hơn 67 món Việt Nam — ước lượng khối lượng theo thể tích 3D và phân tích dinh dưỡng cá nhân hóa theo thể trạng của bạn.",
         chips=None):
    if chips is None:
        chips = [
            ("YOLOv26", "mô hình nhận diện"),
            ("VietFood67", "món ăn Việt"),
            ("SAM2 + Depth", "ước lượng khẩu phần"),
            ("mAP50 · 0.95", "độ chính xác"),
        ]
    img_b64 = img_to_base64(IMG_DIR / banner)
    chips_html = "".join(
        f'<span class="hero-chip"><b>{v}</b> {label}</span>' for v, label in chips
    )
    return _compact(f"""
    <div class="hero">
        <img class="hero-img" src="data:image/png;base64,{img_b64}">
        <div class="hero-overlay">
            <span class="hero-eyebrow">✦ {eyebrow}</span>
            <div class="hero-title">{title}</div>
            <div class="hero-subtitle">{subtitle}</div>
            <div class="hero-chips">{chips_html}</div>
        </div>
    </div>
    """)


def section_header(title, sub=""):
    sub_html = f'<div class="section-sub">{sub}</div>' if sub else ""
    return f'<div class="section-title">{title}</div>{sub_html}'


def metric_chips(items):
    """Hàng chip thống kê ngắn: [(value, label), ...]"""
    chips = "".join(
        f'<span class="metric-chip"><b>{v}</b> {label}</span>' for v, label in items
    )
    return f'<div class="metric-chip-row">{chips}</div>'


def divider_dot(label):
    return f'<div class="divider-dot">{label}</div>'


# ── KPI cards ─────────────────────────────────────────────────────────
def kpi_card(label, value, unit="", sub="", icon="", accent="amber", std=""):
    std_html = f'<span class="kpi-std"> ± {std}</span>' if std else ""
    unit_html = f'<span class="kpi-unit">{unit}</span>' if unit else ""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return _compact(f"""
    <div class="kpi-card kpi-{accent}">
        <span class="kpi-icon">{icon}</span>
        <div class="kpi-value">{value}{std_html}{unit_html}</div>
        <div class="kpi-label">{label}</div>
        {sub_html}
    </div>
    """)


def kpi_row(cards):
    return f'<div class="kpi-row">{"".join(cards)}</div>'


# ── BMI ───────────────────────────────────────────────────────────────
def bmi_classify(bmi):
    """(nhãn tiếng Việt, màu hex) theo ngưỡng BMI chuẩn."""
    if bmi < 18.5:
        return "Thiếu cân", "#60A5FA"
    if bmi < 25:
        return "Bình thường", "#4ADE80"
    if bmi < 30:
        return "Thừa cân", "#FBBF24"
    return "Béo phì", "#F87171"


def bmi_gauge(bmi):
    """Thước đo BMI có kim chỉ, vùng 14–40 chia theo ngưỡng WHO."""
    pos = (min(max(bmi, 14.0), 40.0) - 14.0) / 26.0 * 100
    label, color = bmi_classify(bmi)
    return _compact(f"""
    <div class="bmi-gauge-wrap">
        <div class="bmi-gauge-head">
            <span class="bmi-gauge-value">{bmi:.1f} <span class="u">kg/m²</span></span>
            <span class="bmi-class-chip" style="--chip-c: {color};">{label}</span>
        </div>
        <div class="bmi-track" style="position: relative;">
            <div class="bmi-zone z1"></div><div class="bmi-zone z2"></div>
            <div class="bmi-zone z3"></div><div class="bmi-zone z4"></div>
            <div class="bmi-pin" style="--pin-pos: {pos:.1f}%;"></div>
        </div>
        <div class="bmi-scale"><span>14</span><span>18.5</span><span>25</span><span>30</span><span>40</span></div>
        <div class="bmi-legend">
            <span class="bmi-legend-item"><span class="bmi-dot" style="background:#60A5FA;"></span>Thiếu cân (&lt;18.5)</span>
            <span class="bmi-legend-item"><span class="bmi-dot" style="background:#4ADE80;"></span>Bình thường (18.5–24.9)</span>
            <span class="bmi-legend-item"><span class="bmi-dot" style="background:#FBBF24;"></span>Thừa cân (25–29.9)</span>
            <span class="bmi-legend-item"><span class="bmi-dot" style="background:#F87171;"></span>Béo phì (≥30)</span>
        </div>
    </div>
    """)


# ── Progress / RDA ────────────────────────────────────────────────────
def progress_row(label, value, target, unit, kind="goal"):
    """Thanh tiến độ. kind='goal': gần 100% là tốt; kind='limit': vượt là xấu."""
    pct = 0 if not target else value / target * 100
    pct = max(0.0, pct)
    width = min(pct, 100.0)
    if kind == "limit":
        if pct <= 70:
            color = "#4ADE80"
        elif pct <= 100:
            color = "#FBBF24"
        else:
            color = "#F87171"
    else:
        if pct < 50:
            color = "#60A5FA"
        elif pct <= 110:
            color = "#4ADE80"
        else:
            color = "#FBBF24"
    return _compact(f"""
    <div class="rda-item">
        <div class="rda-head">
            <span class="rda-name">{label}</span>
            <span class="rda-val"><b>{value:.1f}</b> / {target:.0f} {unit} · {pct:.0f}%</span>
        </div>
        <div class="rda-bar"><div class="rda-fill" style="--fill-c: {color}; width: {width:.1f}%;"></div></div>
    </div>
    """)


def rda_panel(total_nutrition, rda):
    """So sánh bữa ăn vừa quét với nhu cầu khuyến nghị hằng ngày."""
    rows = []
    mapping = [
        ("Calories", "Calo", "goal", "kcal"),
        ("Protein", "Protein", "goal", "g"),
        ("Fat", "Chất béo", "limit", "g"),
        ("Sugar", "Đường", "limit", "g"),
        ("Salt", "Muối", "limit", "g"),
    ]
    for key, label, kind, unit in mapping:
        target = rda.get(key, 0) if rda else 0
        if not target:
            continue
        rows.append(progress_row(label, float(total_nutrition.get(key, 0) or 0),
                                 float(target), unit, kind))
    note = ""
    if rows:
        note = ('<div class="rda-note">💡 Thanh tiến độ so với <b>mục tiêu hằng ngày</b> của bạn '
                '(tính từ BMI/TDEE ở tab Thể trạng). Xanh: an toàn · Vàng: cần lưu ý · Đỏ: đã vượt mức.</div>')
    return f'<div class="rda-panel">{"".join(rows)}{note}</div>'


def macro_target_panel(rda, calories_target):
    """Phân bổ macro khuyến nghị theo % năng lượng (protein 20% · béo 25% · carb 55%)."""
    rows = []
    for label, kcal_pct, color, icon in [
        ("Carb (chính)", 0.55, "#FEC51C", "🍚"),
        ("Chất béo", 0.25, "#FF8A3D", "🥑"),
        ("Protein", 0.20, "#60A5FA", "🍗"),
    ]:
        kcal = calories_target * kcal_pct
        grams = kcal / (4 if kcal_pct != 0.25 else 9)
        pct = kcal_pct * 100
        rows.append(_compact(f"""
        <div class="rda-item">
            <div class="rda-head">
                <span class="rda-name">{icon} {label}</span>
                <span class="rda-val"><b>{grams:.0f} g</b>/ngày · {pct:.0f}% năng lượng · {kcal:.0f} kcal</span>
            </div>
            <div class="rda-bar"><div class="rda-fill" style="--fill-c: {color}; width: {pct:.0f}%;"></div></div>
        </div>
        """))
    note = ('<div class="rda-note">💡 Phân bổ macro theo khuyến nghị cho mục tiêu của bạn, '
            'dựa trên tổng năng lượng mục tiêu ở trên.</div>')
    return f'<div class="rda-panel">{"".join(rows)}{note}</div>'


# ── Biểu đồ ───────────────────────────────────────────────────────────
def _dark_layout(fig, height=300, legend=False):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Be Vietnam Pro, Segoe UI, sans-serif", color="#B3A795", size=12),
        margin=dict(l=10, r=10, t=28 if legend else 10, b=10),
        height=height,
        showlegend=legend,
    )
    if legend:
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02,
                                      xanchor="center", x=0.5,
                                      font=dict(color="#F5EFE6", size=11)))
    return fig


def donut_macro_fig(protein, fat, carbs, calories):
    """Biểu đồ tròn tỷ lệ macro của bữa ăn, hiển thị tổng calo ở giữa."""
    values = [protein or 0, fat or 0, carbs or 0]
    if sum(values) <= 0:
        values = [1, 1, 1]
    fig = go.Figure(go.Pie(
        labels=["Protein", "Chất béo", "Carb"],
        values=values,
        hole=0.66,
        marker=dict(colors=["#60A5FA", "#FF8A3D", "#FEC51C"],
                    line=dict(color="#1E1913", width=2)),
        textinfo="percent",
        textfont=dict(color="#14110C", size=13),
        hovertemplate="%{label}: %{value:.1f} g<extra></extra>",
        sort=False,
    ))
    _dark_layout(fig, height=280)
    fig.add_annotation(
        text=f"<b>{calories:.0f}</b><br><span style='font-size:11px;color:#B3A795'>kcal</span>",
        showarrow=False, font=dict(color="#F5EFE6", size=20), font_family="Be Vietnam Pro",
    )
    return fig


def weight_projection_fig(weight, height, goal, weeks=12):
    """Dự báo đường cân nặng 12 tuần nếu duy trì thặng hụt/thặng dư mục tiêu."""
    healthy_max = 24.9 * (height / 100) ** 2
    healthy_mid = 22.0 * (height / 100) ** 2
    weekly = {"lose": -0.45, "gain": +0.35, "maintain": 0.0}.get(goal, 0.0)

    x = list(range(weeks + 1))
    y = [weight + weekly * w for w in x]
    # Giảm cân dừng ở mức cân nặng khỏe mạnh, không giảm vô hạn
    if weekly < 0:
        y = [max(v, healthy_mid) for v in y]
    elif weekly > 0:
        y = [min(v, healthy_max) for v in y]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=x, y=[weight] * len(x), mode="lines", name="Cân nặng hiện tại",
        line=dict(color="#7D7264", width=1.5, dash="dot"),
        hovertemplate="Hiện tại: %{y:.1f} kg<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=x, y=y, mode="lines+markers", name="Dự báo",
        line=dict(color="#FEC51C", width=3),
        marker=dict(size=6, color="#FF8A3D"),
        hovertemplate="Tuần %{x}: %{y:.1f} kg<extra></extra>",
    ))
    band_min, band_max = min(weight, healthy_mid), max(weight, healthy_mid)
    fig.add_hrect(y0=band_min, y1=band_max, fillcolor="#4ADE80", opacity=0.10,
                  line_width=0, annotation_text="Vùng cân nặng khỏe mạnh",
                  annotation_font=dict(color="#4ADE80", size=11))
    goal_label = {"lose": "giảm cân", "gain": "tăng cân", "maintain": "giữ cân"}.get(goal, "")
    fig.update_yaxes(title_text="Cân nặng (kg)", gridcolor="rgba(255,255,255,0.06)")
    fig.update_xaxes(title_text=f"Tuần (mục tiêu: {goal_label})",
                     gridcolor="rgba(255,255,255,0.06)", tick0=0, dtick=2)
    _dark_layout(fig, height=300, legend=True)
    return fig


# ── Traffic-light & dish cards ────────────────────────────────────────
def traffic_chip(nutrient, value_str, level_desc, color):
    """Chip màu giao thông cho một chất dinh dưỡng."""
    name = VI_NUTRIENT.get(nutrient, nutrient)
    level = VI_LEVEL.get(level_desc, level_desc)
    red_cls = " t-red" if color.upper() in ("#FB4D44", "#FF4A3F") else ""
    return _compact(f"""
    <div class="traffic-chip{red_cls}" style="background: {color};">
        <span class="t-name">{name}</span>
        <span class="t-val">{value_str}</span>
        <span class="t-lvl">{level}</span>
    </div>
    """)


def dish_card(name, conf, serving, thumb_html, chips_html, extra_html=""):
    """Card một món ăn: ảnh crop + tên + chip dinh dưỡng traffic-light."""
    conf_html = f'<span class="dish-conf">{conf}%</span>' if conf else ""
    return _compact(f"""
    <div class="dish-card">
        <div class="dish-head">
            {thumb_html}
            <div>
                <p class="dish-name">{name} {conf_html}</p>
                <span class="dish-serving">{serving}</span>
                {extra_html}
            </div>
        </div>
        <div class="dish-chips">{chips_html}</div>
    </div>
    """)


def thumb_img(b64_jpeg, cls="dish-thumb"):
    return f'<img class="{cls}" src="data:image/jpeg;base64,{b64_jpeg}">'


def vi_serving(serving):
    """Dịch chuỗi khẩu phần (từ class_names / volume pipeline) sang tiếng Việt."""
    if not serving:
        return ""
    s = str(serving)
    s = s.replace("reference serving", "khẩu phần tham chiếu")
    s = s.replace("estimated portion", "khẩu phần ước lượng")
    s = s.replace("per 100g", "mỗi 100 g")
    return s


def portion_badge_html(volume_cm3, mass_g, mass_std_g, confidence_level):
    return (f"<span class='portion-badge portion-{confidence_level}'>"
            f"{volume_cm3:.0f} cm³ · {mass_g:.0f} ± {mass_std_g:.0f} g · "
            f"độ tin cậy {confidence_level}</span>")


_BACKEND_DISPLAY = {
    "FoodSAMSegmenter": "FoodSAM (SAM2 + SETR + tách nguyên liệu)",
    "MobileSAMSegmenter": "MobileSAM (TinyViT theo bbox YOLO)",
    "SAM2Segmenter": "SAM2 (theo bbox YOLO)",
}


def format_duration(seconds):
    """Định dạng số giây thành chuỗi tiếng Việt: '0,4 giây' / '1 phút 42 giây'."""
    s = float(max(0.0, seconds))
    if s < 10:
        return f"{s:.1f} giây"
    minutes, sec = divmod(int(round(s)), 60)
    if minutes == 0:
        return f"{sec} giây"
    if minutes == 1:
        return f"1 phút {sec} giây"
    return f"{minutes} phút {sec} giây"


def time_note_html(yolo_s=None, pipeline_s=None, backend_label=None):
    """Chip thời gian xử lý: nhận diện YOLO → pipeline ước lượng khẩu phần → tổng."""
    chips = []
    if yolo_s is not None:
        chips.append(f"<b>{format_duration(yolo_s)}</b> nhận diện (YOLO)")
    if pipeline_s is not None:
        stage = ("pipeline ước lượng khẩu phần (FoodSAM)" if backend_label == "FoodSAM"
                 else "pipeline ước lượng khẩu phần (MobileSAM)" if backend_label == "MobileSAM"
                 else "pipeline ước lượng khẩu phần (SAM2)" if backend_label == "SAM2"
                 else "pipeline ước lượng khẩu phần")
        chips.append(f"<b>{format_duration(pipeline_s)}</b> {stage}")
    if not chips:
        return ""
    total = (yolo_s or 0.0) + (pipeline_s or 0.0)
    return ('<div class="metric-chip-row"><span class="metric-chip">⏱ '
            + " · ".join(chips)
            + f' · tổng <b>{format_duration(total)}</b></span></div>')


def volume_note_html(scale_source=None, error=None, requested_backend=None,
                     backend_used=None, fallback_used=False, seg_error=None):
    lines = []
    if scale_source == "reference_serving_fallback":
        lines.append(
            "<div class='volume-status-note' style='border-left-color: #F59E0B;'>⚠️ "
            "<b>Không phát hiện marker ArUco 30 mm hoặc bảng bàn cờ</b> "
            "(<code>reference_serving_fallback</code>) — hệ thống không ước lượng thể tích "
            "bằng phỏng đoán đĩa mà hiển thị dinh dưỡng theo <b>khẩu phần tham chiếu chuẩn</b>. "
            "Hãy chụp lại kèm marker ArUco 30 mm để ước lượng đúng cho bữa ăn của bạn.</div>"
        )
        return "".join(lines)
    if scale_source:
        backend_html = ""
        if backend_used:
            backend_html = f" · Backend: <b>{_BACKEND_DISPLAY.get(backend_used, backend_used)}</b>"
        lines.append(
            f"<div class='volume-status-note'>⚖️ <b>Ước lượng theo khẩu phần</b> "
            f"(nguồn tỉ lệ: <b>{scale_source}</b>{backend_html}) — giá trị dinh dưỡng "
            f"được tính theo thể tích món ăn thực tế trong ảnh của bạn.</div>")
        if requested_backend == "foodsam" and (fallback_used or
                                               (backend_used and backend_used != "FoodSAMSegmenter")):
            reason = (seg_error or "không rõ nguyên nhân").strip().splitlines()[-1][:160]
            lines.append(
                f"<div class='volume-status-note' style='border-left-color: #F87171;'>⚠️ "
                f"<b>FoodSAM đã lỗi</b> ({reason}) — món ăn dùng mặt nạ dự phòng theo bbox "
                f"của SAM2/GrabCut nên <b>KHÔNG có tách nguyên liệu</b> ngoài bbox. "
                f"Hãy kiểm tra môi trường FoodSAM rồi chạy lại.</div>")
    else:
        note = ("<div class='volume-status-note'>ℹ️ Không khả dụng ước lượng thể tích — "
                "hiển thị dinh dưỡng theo <b>khẩu phần tham chiếu</b> chuẩn của từng món.")
        if error:
            short = error.strip().splitlines()[-1][:180] if error.strip() else ""
            note += f"<br><span style='font-size:0.75rem'>Chi tiết lỗi: {short}</span>"
        note += "</div>"
        lines.append(note)
    return "".join(lines)


def no_food_alert():
    return _compact("""
    <div class="no-food-alert">
        <h5>🍽️ Không phát hiện món ăn nào</h5>
        <p>Mô hình không nhận diện được món ăn nào trong ảnh. Hãy thử ảnh chụp gần và đủ sáng hơn,
        hoặc giảm ngưỡng tin cậy rồi thử lại.</p>
    </div>
    """)


def traffic_legend(expander):
    """Nội dung expander giải thích hệ thống màu giao thông."""
    img_b64 = img_to_base64(IMG_DIR / "nutrition-table.png")
    expander.markdown(f"""
<img class="legend-img" src="data:image/png;base64,{img_b64}">
<ul class="legend-list">
    <li><strong class="legend-color-chip" style="background: var(--green-nu);">Xanh (Thấp)</strong> — rất lành mạnh, thoải mái thưởng thức.</li>
    <li><strong class="legend-color-chip" style="background: var(--yellow-nu);">Vàng (Vừa)</strong> — ăn điều độ hoặc kết hợp với lựa chọn lành mạnh hơn.</li>
    <li><strong class="legend-color-chip" style="background: var(--red-nu);">Đỏ (Cao)</strong> — nên hạn chế và tìm lựa chọn thay thế lành mạnh hơn.</li>
</ul>
<p>Giá trị dinh dưỡng chỉ mang tính tham khảo. Xem thêm: <a href="https://www.nutricalc.co.uk/case-study/case-study-uk-traffic-light-front-of-pack-colour-thresholds/">NutriCalc</a>,
<a href="https://heas.health.vic.gov.au/resources/government-guidelines/traffic-light-system/">Healthy Eating Advisory Service</a></p>
""", unsafe_allow_html=True)


def quickstart_bar_html() -> str:
    """Thanh hướng dẫn nhanh 4 bước (lưới 2x2 cân đối) cho người mới bắt đầu."""
    steps = [
        ("BƯỚC 01 · THỂ TRẠNG", "Nhập thông số cá nhân",
         "Điền họ tên, tuổi, giới tính, chiều cao, cân nặng và mục tiêu để tính BMI, TDEE và xuất phiếu PDF."),
        ("BƯỚC 02 · QUÉT MÓN ĂN", "Tải ảnh & Marker ArUco",
         "Chọn Tải ảnh lên (1 ảnh) hoặc Đa góc chụp (2–5 ảnh) kèm marker ArUco 30 mm để đo khối lượng 3D."),
        ("BƯỚC 03 · KẾT QUẢ", "Kiểm tra Calo & Đèn màu",
         "Xem khối lượng (g), bảng dinh dưỡng chi tiết, mức đáp ứng TDEE và tải báo cáo CSV/JSON."),
        ("BƯỚC 04 · TƯ VẤN", "Bù trừ Calo bữa tiếp theo",
         "Mở tab Tư vấn dinh dưỡng để trừ calo bữa vừa ăn khỏi TDEE và nhận gợi ý thực đơn món Việt phù hợp."),
    ]
    cards = "".join(
        f'<div class="quickstart-step">'
        f'<span class="qs-num">{num}</span>'
        f'<div class="qs-title">{title}</div>'
        f'<div class="qs-desc">{desc}</div>'
        f'</div>'
        for num, title, desc in steps
    )
    return _compact(f'<div class="quickstart-bar">{cards}</div>')


def user_guide_cards() -> str:
    """Thẻ hướng dẫn sử dụng chi tiết 4 bước (lưới 2x2 cân đối) trong tab Hướng dẫn."""
    cards_data = [
        ("BƯỚC 01", "🧬 Nhập thể trạng & Xuất phiếu PDF", [
            "Mở tab <b>Thể trạng</b> và điền đầy đủ: <b>Họ và tên</b>, Tuổi, Giới tính, Chiều cao (cm), Cân nặng (kg).",
            "Chọn đúng <b>Mức độ vận động</b> hằng ngày và <b>Mục tiêu</b> (Giảm cân / Giữ cân / Tăng cân).",
            "Hệ thống tự động tính <b>BMI</b>, <b>TDEE</b>, lượng Protein/Carb/Chất béo/Đường/Muối cần thiết và dự báo 12 tuần.",
            "Cuộn xuống cuối tab Thể trạng và nhấn <b>Xuất Phiếu Thông Tin Dinh Dưỡng (PDF)</b> để lưu hoặc in phiếu cá nhân.",
        ]),
        ("BƯỚC 02", "📸 Chụp ảnh & Quét món ăn 3D", [
            "Mở tab <b>Quét món ăn</b>: chọn <b>Tải ảnh lên</b> (1 ảnh) hoặc <b>Đa góc chụp (2–5 ảnh)</b> để tăng độ chính xác.",
            "Đặt <b>marker ArUco 30 mm</b> phẳng trên mặt bàn bên cạnh tô/đĩa để hệ thống quy đổi chính xác thể tích (cm³) sang gam (g).",
            "Nếu ảnh không có marker ArUco, hệ thống sẽ hiển thị dinh dưỡng theo <b>khẩu phần tham chiếu chuẩn</b>.",
            "Nhấn nút <b>Dự đoán</b> hoặc <b>Phân tích đa góc chụp</b>. Giữ mặc định <b>MobileSAM</b> để đạt tốc độ xử lý nhanh nhất.",
        ]),
        ("BƯỚC 03", "📊 Đọc bảng dinh dưỡng & Đèn giao thông", [
            "Kiểm tra khung nhận diện tên món ăn, <b>bản đồ chiều sâu</b> và <b>mặt nạ phân đoạn</b> bên dưới kết quả.",
            "Theo dõi thanh <b>So với nhu cầu hằng ngày</b> để biết bữa ăn chiếm bao nhiêu % calo mục tiêu từ tab Thể trạng.",
            "Màu sắc dinh dưỡng: <b style='color:#85BB2F'>Xanh</b> (thấp/an toàn) · <b style='color:#FECB02'>Vàng</b> (trung bình) · <b style='color:#FB4D44'>Đỏ</b> (cao, nên cân đối).",
            "Có thể tải nhanh kết quả bữa ăn dưới dạng <b>JPG / CSV / JSON</b>.",
        ]),
        ("BƯỚC 04", "💬 Tư vấn & Lên thực đơn bữa tiếp theo", [
            "Sau khi quét xong bữa ăn, chuyển sang tab <b>Tư vấn dinh dưỡng</b>.",
            "Nhấn câu hỏi gợi ý đầu tiên để hệ thống tự <b>trừ calo bữa vừa ăn khỏi TDEE ngày</b> của bạn.",
            "Nhận đề xuất các món ăn Việt Nam chuẩn từ CSDL Dinh dưỡng Quốc gia phù hợp với lượng calo và đạm còn thiếu.",
            "Bạn cũng có thể hỏi thêm về cách phối hợp thực đơn hằng ngày sao cho bám sát mục tiêu cá nhân.",
        ]),
    ]
    cards = []
    for num, title, bullets in cards_data:
        li_html = "".join(f"<li>{b}</li>" for b in bullets)
        cards.append(
            f'<div class="guide-card">'
            f'<span class="guide-num">{num}</span>'
            f'<div class="guide-card-title">{title}</div>'
            f'<ul>{li_html}</ul>'
            f'</div>'
        )
    return _compact(f'<div class="guide-grid">{"".join(cards)}</div>')
