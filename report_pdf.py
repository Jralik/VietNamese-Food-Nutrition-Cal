"""PDF generator for personal health profile and RNI 2016 daily nutrition targets."""

import datetime
import io
import os
from typing import Any, Dict, Tuple

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _find_unicode_fonts() -> Tuple[str, str]:
    """Locate a Unicode-capable regular + bold TTF font pair for Vietnamese text."""
    candidates = [
        (r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\arialbd.ttf"),
        (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\segoeuib.ttf"),
        (r"C:\Windows\Fonts\tahoma.ttf", r"C:\Windows\Fonts\tahomabd.ttf"),
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    try:
        import matplotlib
        mpl_ttf = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        candidates.append((
            os.path.join(mpl_ttf, "DejaVuSans.ttf"),
            os.path.join(mpl_ttf, "DejaVuSans-Bold.ttf"),
        ))
    except Exception:
        pass

    for reg_path, bold_path in candidates:
        if os.path.isfile(reg_path):
            return reg_path, bold_path if os.path.isfile(bold_path) else reg_path
    return "", ""


def _register_fonts() -> Tuple[str, str]:
    reg_name = "VietSans"
    bold_name = "VietSans-Bold"
    if reg_name in pdfmetrics.getRegisteredFontNames():
        return reg_name, bold_name

    reg_path, bold_path = _find_unicode_fonts()
    if reg_path:
        pdfmetrics.registerFont(TTFont(reg_name, reg_path))
        pdfmetrics.registerFont(TTFont(bold_name, bold_path))
        return reg_name, bold_name
    return "Helvetica", "Helvetica-Bold"


def generate_health_profile_pdf(
    profile: Dict[str, Any],
    bmi: float,
    bmi_label: str,
    bmr: float,
    tdee: float,
    user_rda: Dict[str, float],
    goal_vi: Dict[str, str],
    sex_vi: Dict[str, str],
    activity_vi: Dict[float, str],
) -> bytes:
    """Build a 1-page A4 Vietnamese nutrition & health profile report in memory."""
    font_reg, font_bold = _register_fonts()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="Phieu Thong Tin & Nhu Cau Dinh Duong Ca Nhan",
    )

    styles = getSampleStyleSheet()
    s_title = ParagraphStyle(
        "TitleVi", parent=styles["Normal"], fontName=font_bold, fontSize=15,
        leading=19, textColor=colors.HexColor("#FAF5EE"),
    )
    s_sub = ParagraphStyle(
        "SubVi", parent=styles["Normal"], fontName=font_reg, fontSize=8.5,
        leading=12, textColor=colors.HexColor("#FEC51C"),
    )
    s_h2 = ParagraphStyle(
        "H2Vi", parent=styles["Normal"], fontName=font_bold, fontSize=10.5,
        leading=14, textColor=colors.HexColor("#1F1A14"), spaceBefore=4, spaceAfter=4,
    )
    s_cell = ParagraphStyle(
        "CellVi", parent=styles["Normal"], fontName=font_reg, fontSize=9,
        leading=12.5, textColor=colors.HexColor("#222222"),
    )
    s_cell_bold = ParagraphStyle(
        "CellBoldVi", parent=s_cell, fontName=font_bold, textColor=colors.HexColor("#110E0A"),
    )
    s_note = ParagraphStyle(
        "NoteVi", parent=styles["Normal"], fontName=font_reg, fontSize=8,
        leading=11.5, textColor=colors.HexColor("#555555"),
    )

    now_str = datetime.datetime.now().strftime("%d/%m/%Y %H:%M")
    full_name = str(profile.get("full_name", "") or "").strip() or "Khách hàng / Người dùng"
    user_note = str(profile.get("note", "") or "").strip()
    sex_str = sex_vi.get(profile.get("sex", "female"), "Nữ")
    age = int(profile.get("age", 25))
    height = float(profile.get("height", 170.0))
    weight = float(profile.get("weight", 65.0))
    act_val = float(profile.get("activity_factor", 1.2))
    act_str = activity_vi.get(act_val, f"Hệ số {act_val}")
    goal_key = profile.get("goal", "maintain")
    goal_str = goal_vi.get(goal_key, "Giữ cân")

    cal_target = float(user_rda.get("Calories", tdee))
    prot_target = float(user_rda.get("Protein", weight * 1.6))
    fat_target = float(user_rda.get("Fat", (cal_target * 0.25) / 9.0))
    sat_target = float(user_rda.get("Saturates", (cal_target * 0.08) / 9.0))
    carb_target = max(0.0, (cal_target * 0.55) / 4.0)
    sugar_target = float(user_rda.get("Sugar", 50.0))
    salt_target = float(user_rda.get("Salt", 6.0))
    is_male = str(profile.get("sex", "female")).lower() == "male"
    iron_rni = 11.0 if is_male else 18.0
    zinc_rni = 10.0 if is_male else 8.0

    elements = []

    # Header banner
    banner_table = Table(
        [
            [Paragraph("PHIẾU THÔNG TIN & NHU CẦU DINH DƯỠNG CÁ NHÂN", s_title)],
            [Paragraph(
                f"Hệ thống FoodDetector · Chuẩn tham chiếu RNI 2016 (Viện Dinh dưỡng) & Mifflin-St Jeor · Ngày xuất: {now_str}",
                s_sub,
            )],
        ],
        colWidths=[178 * mm],
    )
    banner_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#1F1A14")),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (0, 0), 9),
        ("BOTTOMPADDING", (0, 0), (0, 0), 2),
        ("TOPPADDING", (0, 1), (0, 1), 0),
        ("BOTTOMPADDING", (0, 1), (0, 1), 9),
        ("LINEBELOW", (0, -1), (-1, -1), 2, colors.HexColor("#FEC51C")),
    ]))
    elements.append(banner_table)
    elements.append(Spacer(1, 5 * mm))

    # Section 1: Personal profile & metrics
    elements.append(Paragraph("I. THÔNG TIN CÁ NHÂN & CHỈ SỐ THỂ TRẠNG", s_h2))
    info_rows = [
        [
            Paragraph("Họ và tên:", s_cell_bold), Paragraph(full_name, s_cell),
            Paragraph("Giới tính / Tuổi:", s_cell_bold), Paragraph(f"{sex_str} · {age} tuổi", s_cell),
        ],
        [
            Paragraph("Chiều cao / Cân nặng:", s_cell_bold), Paragraph(f"{height:.0f} cm · {weight:.1f} kg", s_cell),
            Paragraph("Chỉ số BMI:", s_cell_bold), Paragraph(f"{bmi:.1f} kg/m² ({bmi_label})", s_cell),
        ],
        [
            Paragraph("Mức độ vận động:", s_cell_bold), Paragraph(act_str, s_cell),
            Paragraph("Mục tiêu:", s_cell_bold), Paragraph(goal_str, s_cell),
        ],
        [
            Paragraph("BMR / TDEE:", s_cell_bold), Paragraph(f"{bmr:.0f} kcal / {tdee:.0f} kcal", s_cell),
            Paragraph("Calo mục tiêu/ngày:", s_cell_bold), Paragraph(f"{cal_target:.0f} kcal/ngày", s_cell_bold),
        ],
    ]
    if user_note:
        info_rows.append([
            Paragraph("Ghi chú cá nhân:", s_cell_bold),
            Paragraph(user_note, s_cell),
            Paragraph("", s_cell),
            Paragraph("", s_cell),
        ])

    info_table = Table(info_rows, colWidths=[38 * mm, 51 * mm, 38 * mm, 51 * mm])
    info_style = [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8CFC2")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#FAF5EE")),
        ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#FAF5EE")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if user_note:
        info_style.append(("SPAN", (1, len(info_rows) - 1), (3, len(info_rows) - 1)))
    info_table.setStyle(TableStyle(info_style))
    elements.append(info_table)
    elements.append(Spacer(1, 5 * mm))

    # Section 2: Daily Nutrient Targets Table
    elements.append(Paragraph("II. BẢNG NHU CẦU CÁC CHẤT DINH DƯỠNG KHUYẾN NGHỊ HẰNG NGÀY", s_h2))
    nutr_rows = [
        [
            Paragraph("Nhóm / Chỉ tiêu dinh dưỡng", s_cell_bold),
            Paragraph("Nhu cầu / Giới hạn", s_cell_bold),
            Paragraph("Ghi chú & Chuẩn tham chiếu", s_cell_bold),
        ],
        [
            Paragraph("Năng lượng mục tiêu", s_cell_bold),
            Paragraph(f"{cal_target:.0f} kcal/ngày", s_cell_bold),
            Paragraph(f"Tính từ TDEE ({tdee:.0f} kcal) theo mục tiêu {goal_str.lower()}", s_cell),
        ],
        [
            Paragraph("Chất đạm (Protein)", s_cell),
            Paragraph(f"{prot_target:.1f} g/ngày", s_cell),
            Paragraph("1.6 g/kg cân nặng (~20% năng lượng khuyến nghị)", s_cell),
        ],
        [
            Paragraph("Tinh bột (Carbohydrate / Glucid)", s_cell),
            Paragraph(f"{carb_target:.1f} g/ngày", s_cell),
            Paragraph("Khoảng 55% tổng năng lượng mục tiêu trong ngày", s_cell),
        ],
        [
            Paragraph("Chất béo (Lipid)", s_cell),
            Paragraph(f"{fat_target:.1f} g/ngày", s_cell),
            Paragraph("Khoảng 25% tổng năng lượng mục tiêu trong ngày", s_cell),
        ],
        [
            Paragraph("Chất béo bão hòa (giới hạn tối đa)", s_cell),
            Paragraph(f"≤ {sat_target:.1f} g/ngày", s_cell),
            Paragraph("Không vượt quá 8% tổng năng lượng để bảo vệ tim mạch", s_cell),
        ],
        [
            Paragraph("Đường tự do (giới hạn tối đa)", s_cell),
            Paragraph(f"≤ {sugar_target:.0f} g/ngày", s_cell),
            Paragraph("Theo khuyến nghị WHO (hạn chế đồ uống & bánh kẹo ngọt)", s_cell),
        ],
        [
            Paragraph("Muối / Natri (giới hạn tối đa)", s_cell),
            Paragraph(f"≤ {salt_target:.1f} g muối (≤ 2,000 mg Na)", s_cell),
            Paragraph("Chuẩn WHO & Viện Dinh dưỡng Quốc gia RNI 2016", s_cell),
        ],
        [
            Paragraph("Vi chất thiết yếu (RNI 2016)", s_cell),
            Paragraph(f"Ca: 800 mg · Fe: {iron_rni:.0f} mg · Zn: {zinc_rni:.0f} mg", s_cell),
            Paragraph("Cholesterol tối đa ≤ 300 mg/ngày (người trưởng thành)", s_cell),
        ],
    ]
    nutr_table = Table(nutr_rows, colWidths=[58 * mm, 48 * mm, 72 * mm])
    nutr_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8CFC2")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEC51C")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FCF9F4")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    elements.append(nutr_table)
    elements.append(Spacer(1, 5 * mm))

    # Section 3: Meal Distribution Guide
    elements.append(Paragraph("III. PHÂN BỔ NĂNG LƯỢNG GỢI Ý TRONG NGÀY", s_h2))
    meal_rows = [
        [
            Paragraph("Bữa ăn", s_cell_bold),
            Paragraph("Tỷ lệ khuyến nghị", s_cell_bold),
            Paragraph("Mức Calo gợi ý", s_cell_bold),
            Paragraph("Gợi ý thực đơn cân đối", s_cell_bold),
        ],
        [
            Paragraph("Bữa sáng", s_cell_bold),
            Paragraph("25%", s_cell),
            Paragraph(f"~{cal_target * 0.25:.0f} kcal", s_cell),
            Paragraph("Phở, bún, bánh mì trứng hoặc xôi kèm đạm nạc", s_cell),
        ],
        [
            Paragraph("Bữa trưa", s_cell_bold),
            Paragraph("35%", s_cell),
            Paragraph(f"~{cal_target * 0.35:.0f} kcal", s_cell),
            Paragraph("Cơm, món mặn giàu đạm, canh và rau xanh đa dạng", s_cell),
        ],
        [
            Paragraph("Bữa tối", s_cell_bold),
            Paragraph("30%", s_cell),
            Paragraph(f"~{cal_target * 0.30:.0f} kcal", s_cell),
            Paragraph("Ưu tiên đạm dễ tiêu (cá, gà, đậu hũ), tăng cường rau củ", s_cell),
        ],
        [
            Paragraph("Bữa phụ", s_cell_bold),
            Paragraph("10%", s_cell),
            Paragraph(f"~{cal_target * 0.10:.0f} kcal", s_cell),
            Paragraph("Trái cây ít ngọt, sữa chua không đường hoặc các loại hạt", s_cell),
        ],
    ]
    meal_table = Table(meal_rows, colWidths=[28 * mm, 32 * mm, 32 * mm, 86 * mm])
    meal_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8CFC2")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#262018")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#FAF5EE")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FCF9F4")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    # Make header row text light inside dark meal_table header
    for col_i in range(4):
        s_hdr = ParagraphStyle("HdrDarkVi", parent=s_cell_bold, textColor=colors.HexColor("#FAF5EE"))
        meal_rows[0][col_i] = Paragraph(meal_rows[0][col_i].text, s_hdr)
    meal_table = Table(meal_rows, colWidths=[28 * mm, 32 * mm, 32 * mm, 86 * mm])
    meal_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D8CFC2")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#262018")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FCF9F4")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]))
    elements.append(meal_table)
    elements.append(Spacer(1, 5 * mm))

    elements.append(Paragraph(
        "<b>Lưu ý y tế:</b> Phiếu thông tin này được tổng hợp tự động dựa trên công thức Mifflin-St Jeor và Bảng Nhu cầu dinh dưỡng khuyến nghị "
        "cho người Việt Nam (RNI 2016) chỉ nhằm mục đích tham khảo. Nếu bạn có bệnh lý nền (tiểu đường, tim mạch, thận, thai kỳ...), "
        "hãy tham khảo trực tiếp bác sĩ hoặc chuyên gia dinh dưỡng trước khi áp dụng chế độ ăn.",
        s_note,
    ))

    doc.build(elements)
    return buf.getvalue()
