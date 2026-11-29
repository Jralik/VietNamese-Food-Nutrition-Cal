"""
Update master thesis Word document with completed V1(b), V2, and V3 (RQ7)
experimental results while preserving existing styles, fonts, and table borders.

Target:
  d:\Document\Year4_Semester1\KhoaLuanTotNghiep\Doc\65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx
Backup:
  d:\Document\Year4_Semester1\KhoaLuanTotNghiep\Doc\65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026_backup_before_v1v2v3.docx
"""
import copy
import shutil
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Pt

DOC_PATH = Path(
    r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\Doc\65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx"
)
BACKUP_PATH = Path(
    r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\Doc\65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026_backup_before_v1v2v3.docx"
)


def set_para_text_keep_style(p, new_text: str, bold: bool = None, italic: bool = None, size_pt: float = None):
    """Replace paragraph text while preserving the first run's font formatting."""
    font_name = "Times New Roman"
    font_size = Pt(size_pt) if size_pt else None
    is_bold = bold
    is_italic = italic
    if p.runs:
        r0 = p.runs[0]
        if r0.font.name:
            font_name = r0.font.name
        if font_size is None and r0.font.size:
            font_size = r0.font.size
        if is_bold is None:
            is_bold = r0.bold
        if is_italic is None:
            is_italic = r0.italic
    p.text = ""
    run = p.add_run(new_text)
    run.font.name = font_name
    if font_size:
        run.font.size = font_size
    if is_bold is not None:
        run.bold = is_bold
    if is_italic is not None:
        run.italic = is_italic


def insert_paragraph_after(ref_p, text: str, style_name: str = None, bold: bool = False, italic: bool = False, size_pt: float = 13.0, align=None):
    """Insert a new paragraph immediately after ref_p."""
    new_p_el = OxmlElement("w:p")
    ref_p._p.addnext(new_p_el)
    new_p = docx.text.paragraph.Paragraph(new_p_el, ref_p._parent)
    if style_name:
        new_p.style = style_name
    elif ref_p.style:
        new_p.style = ref_p.style
    if align is not None:
        new_p.alignment = align
    run = new_p.add_run(text)
    run.font.name = "Times New Roman"
    if size_pt and (not style_name or style_name == "Normal"):
        run.font.size = Pt(size_pt)
    if bold:
        run.bold = True
    if italic:
        run.italic = True
    return new_p


def insert_paragraph_before(ref_p, text: str, style_name: str = None, size_pt: float = 13.0):
    new_p = ref_p.insert_paragraph_before("")
    if style_name:
        new_p.style = style_name
    elif ref_p.style:
        new_p.style = ref_p.style
    run = new_p.add_run(text)
    run.font.name = "Times New Roman"
    if size_pt:
        run.font.size = Pt(size_pt)
    return new_p


def set_cell_text(cell, text: str, bold: bool = False, size_pt: float = 10.5, align=None):
    cell.text = ""
    p = cell.paragraphs[0]
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    run.font.name = "Times New Roman"
    run.font.size = Pt(size_pt)
    run.bold = bold


def clone_row_with_values(table, template_row_idx: int, values: list):
    """Clone an existing table row (preserving exact XML borders/shading) and fill values."""
    tr = copy.deepcopy(table.rows[template_row_idx]._tr)
    table._tbl.append(tr)
    new_row = table.rows[-1]
    for ci, val in enumerate(values):
        if ci < len(new_row.cells):
            cell = new_row.cells[ci]
            # Keep existing paragraph alignment / run font size if present
            orig_size = Pt(10.5)
            orig_align = None
            if cell.paragraphs:
                try:
                    orig_align = cell.paragraphs[0].alignment
                except ValueError:
                    orig_align = None
                if cell.paragraphs[0].runs and cell.paragraphs[0].runs[0].font.size:
                    orig_size = cell.paragraphs[0].runs[0].font.size
            cell.text = ""
            p = cell.paragraphs[0]
            if orig_align is not None:
                p.alignment = orig_align
            run = p.add_run(val)
            run.font.name = "Times New Roman"
            run.font.size = orig_size
    return new_row


def insert_styled_table_after(doc, ref_p, headers: list, rows: list):
    """Create a clean bordered table with shaded header and move it right after ref_p."""
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Set clean single-line borders
    tblPr = tbl._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="444444"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="444444"/>'
        '<w:left w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
        '<w:right w:val="single" w:sz="4" w:space="0" w:color="888888"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="AAAAAA"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="AAAAAA"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)

    # Header row
    for ci, h in enumerate(headers):
        cell = tbl.rows[0].cells[ci]
        shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="D9E2F3"/>')
        cell._tc.get_or_add_tcPr().append(shading)
        set_cell_text(cell, h, bold=True, size_pt=10.5, align=WD_ALIGN_PARAGRAPH.CENTER)

    # Data rows
    for ri, rvals in enumerate(rows):
        for ci, v in enumerate(rvals):
            cell = tbl.rows[ri + 1].cells[ci]
            align = WD_ALIGN_PARAGRAPH.LEFT if ci in (0, len(headers) - 1) else WD_ALIGN_PARAGRAPH.CENTER
            set_cell_text(cell, v, bold=(ci == 0), size_pt=10.0, align=align)

    # Move table XML directly after ref_p
    ref_p._p.addnext(tbl._tbl)
    return tbl


def find_para(doc, substr: str):
    for i, p in enumerate(doc.paragraphs):
        if substr in p.text:
            return i, p
    raise ValueError(f"Paragraph not found containing: {substr}")


def find_table(doc, header_substr: str):
    for i, t in enumerate(doc.tables):
        r0 = " | ".join(c.text.strip() for c in t.rows[0].cells)
        if header_substr in r0:
            return i, t
    raise ValueError(f"Table not found with header containing: {header_substr}")


def main():
    if not DOC_PATH.exists():
        raise FileNotFoundError(DOC_PATH)
    if not BACKUP_PATH.exists():
        shutil.copy2(DOC_PATH, BACKUP_PATH)
        print(f"[Backup] Created {BACKUP_PATH.name}")
    else:
        print(f"[Backup] Preserving existing {BACKUP_PATH.name}")

    doc = docx.Document(str(DOC_PATH))

    # =========================================================================
    # 1. V2: Forensic root cause of YOLO26m .pt (50.4%) vs .onnx (70.8%)
    # =========================================================================
    _, t_4_5 = find_table(doc, "Tập đánh giá & Cấu hình mô hình")
    set_cell_text(
        t_4_5.rows[3].cells[4],
        "0-box: 155/418 ảnh | Tụt giả tạo −20,47% do lỗi không tương thích cờ end2end=True (Ultralytics 8.4.92) khi nạp .pt cục bộ (mặc định end2end=False)",
        size_pt=9.5,
    )

    _, p_442 = find_para(doc, "Kết quả trên tập thực địa Benchmark v2 (418 ảnh / 552 GT, ngưỡng 0,30) cho thấy độ thu hồi của YOLO26m")
    set_para_text_keep_style(
        p_442,
        "Kết quả trên tập thực địa Benchmark v2 (418 ảnh / 552 GT, ngưỡng 0,30) cho thấy độ thu hồi của YOLO26m thấp hơn rõ rệt so với YOLOv10b: YOLO26m ONNX đạt Recall 70,8% (391/552; TH1 = 325, TH2 = 66, FN = 161, FP = 25 và 58/418 ảnh 0-box), còn bản PyTorch (.pt) chỉ đạt 50,4% (278/552, 155/418 ảnh 0-box). Phân tích đối chiếu đồ thị mô hình và trọng số đã xác định nguyên nhân gốc của mức chênh lệch −20,47 điểm % này: cả hai tệp best.pt và best.onnx đều xuất từ cùng một phiên huấn luyện trên Kaggle bằng Ultralytics 8.4.92 với đầu phát hiện một-một không cần NMS (Detect(end2end=True), đầu ra [1, 300, 6]); tệp ONNX đóng gói nguyên vẹn đồ thị end2end=True nên phản ánh đúng hiệu năng thực địa của YOLO26m (70,8%), trong khi nạp tệp .pt cục bộ dưới lớp Detect cũ hơn (mặc định end2end=False) làm sụp điểm tin cậy (ví dụ Cha Gio 8: 0,063 so với 0,963; HomeCook4 (1): 0,259 so với 0,946). Ngay cả ở mức đúng 70,8% của bản ONNX, dù có Precision cao hơn (94,0% so với 88,2%), tỷ lệ bỏ sót thực địa của YOLO26m vẫn cao gấp đôi YOLOv10b (161 so với 80 FN; 58 so với 18 ảnh 0-box). Ngược lại, YOLOv10b (dual-preresize) đạt Recall 85,5% (472/552) và Precision 88,2% (472/535), gồm 368 ca đúng lớp (TH1 = 66,7%), 104 ca nhầm lớp (TH2 = 18,8%, làm MAPE khối lượng tăng từ 32,64% lên 42,69%, chênh +10,05 điểm %), 80 ca bỏ sót (FN = 14,5%, tập trung ở các món phụ nhỏ như Khoai tây chiên 90,9%, Cá 53,3%, Cà chua 46,7%, Rau 30,3%) và 63 hộp thừa (FP), nên YOLOv10b được lựa chọn cho hệ thống vận hành.",
    )
    print("[V2] Updated Section 4.4.2 & Table 4.5")

    # =========================================================================
    # 2. V1(b): Disjoint split v2 \ v1 (341 NEW images) + 5-Fold CV in 4.8.1
    # =========================================================================
    _, t_4_14 = find_table(doc, "Chế độ đánh giá Pipeline")
    clone_row_with_values(
        t_4_14,
        4,
        [
            "Phân tách độc lập v2 \\ v1 (341 ảnh mới, Oracle MS-C)",
            "404 nhóm",
            "59,51",
            "86,17",
            "31,97% (Med 25,41%) / −7,18%",
            "68,70 g (29,93%, N=334)",
        ],
    )
    clone_row_with_values(
        t_4_14,
        4,
        [
            "Phân tách độc lập v2 \\ v1 (341 ảnh mới, E2E)",
            "346 khớp",
            "69,04",
            "95,50",
            "36,82% (Med 27,92%) / −4,74%",
            "84,36 g (42,40%, N=334)",
        ],
    )

    _, p_481_end = find_para(doc, "Bảng 4.15, Hình 4.8 và Hình 4.9 cho thấy nhóm tô nước đạt độ chính xác cao nhất")
    insert_paragraph_after(
        p_481_end,
        "Kiểm chứng tính tổng quát hóa trên phân tách độc lập v2 \\ v1 và kiểm định chéo 5-Fold (giải quyết nguy cơ khớp quá mức): để kiểm định mức độ ổn định của bộ tham số đóng băng (κ = 0,79 cùng chuỗi quy tắc A1–C6) trên ảnh không trùng với tập phát triển ban đầu Benchmark v1 (77 ảnh), đề tài tách riêng 341 ảnh hoàn toàn mới trong v2 \\ v1 (450 đối tượng, 48 lớp, 404 nhóm khối lượng, 334 bữa hoàn chỉnh; không giao với 77 ảnh v1) và chạy lại toàn tuyến không điều chỉnh bất kỳ tham số nào (hai dòng cuối Bảng 4.14). Kết quả trên 341 ảnh mới giữ vững độ ổn định: lõi 3D kết hợp MobileSAM Config C đạt MAE = 59,51 g, RMSE = 86,17 g, MAPE = 31,97% (trung vị 25,41%, r = 0,938) ở cấp nhóm món và MAE = 68,70 g, MAPE = 29,93% (r = 0,934) ở cấp trọn bữa (chế độ tự động toàn tuyến đạt 69,04 g / 36,82% trên 346 nhóm khớp và 84,36 g / 42,40% trên 334 bữa). Bên cạnh đó, kiểm định chéo 5-Fold phân nhóm theo khẩu phần (5-Fold Serving-Grouped Cross-Validation trên 135 khẩu phần / 500 nhóm, bảo đảm các góc chụp cùng một đĩa thức ăn không xuất hiện đồng thời ở tập huấn luyện và kiểm thử) ghi nhận cả 5/5 fold đều hội tụ về cùng hệ số vật lý tối ưu κ = 0,79 với sai số ngoài mẫu (Out-of-Fold CV) MAPE = 30,89%, bám sát mức 30,70% trên toàn tập.",
        style_name="Normal",
        size_pt=13.0,
    )
    print("[V1(b)] Updated Table 4.14 & Section 4.8.1")

    # =========================================================================
    # 3. V3 (RQ7): Section 4.10.2, Eq (4.7), Table 4.22 + Renumber 4.22->4.23, 4.23->4.24
    # =========================================================================
    _, p_410_h = find_para(doc, "4.10. Đánh giá mô-đun khuyến nghị dinh dưỡng dựa trên quy tắc")
    set_para_text_keep_style(
        p_410_h,
        "4.10. Đánh giá mô-đun khuyến nghị dinh dưỡng và khả năng chống ảo giác (RQ6, RQ7)",
    )

    _, p_410_note = find_para(doc, "Lưu ý về phạm vi đánh giá: trong khuôn khổ khóa luận hiện tại")
    set_para_text_keep_style(
        p_410_note,
        "Sau khi xác nhận 100% tính đúng đắn số học của tầng tính toán tất định (Bảng 4.21), mục 4.10.2 tiếp tục đánh giá định lượng khả năng chống ảo giác số liệu (RQ7) của kiến trúc lai khi kết nối với mô hình ngôn ngữ lớn (LLM).",
    )

    # Insert Section 4.10.2 right after p_410_note
    p_h_4102 = insert_paragraph_after(
        p_410_note,
        "4.10.2. Đánh giá định lượng khả năng chống ảo giác số liệu (RQ7)",
        style_name="Heading 3",
    )
    p_setup = insert_paragraph_after(
        p_h_4102,
        "Để kiểm chứng trực tiếp câu hỏi nghiên cứu RQ7, đề tài thực hiện thí nghiệm đối chứng ghép cặp trên nr = 30 kịch bản (10 hồ sơ người dùng đa dạng về giới tính Nam/Nữ, độ tuổi 21–50, BMI từ thiếu cân 17,5 đến béo phì độ 1 là 31,2, mức vận động từ ít vận động đến vận động nhiều, cùng đủ ba mục tiêu giảm cân/giữ cân/tăng cân × 3 bữa ăn thực tế trích xuất trực tiếp từ đầu ra hệ thống trên Benchmark v2: Bún bò Huế 759,1 g kèm rau 83,5 g [706,6 kcal, Na = 1.189,6 mg], Cơm tấm 267,6 g kèm canh 149,4 g [493,8 kcal, Na = 364,7 mg], và Cơm gia đình đa món gồm cơm 275,1 g, thịt bò 145,4 g, chả 70,0 g [655,2 kcal, Na = 124,3 mg]). Cả hai cấu hình sử dụng chung một mô hình LLM (models/gemini-3.5-flash-lite, cố định nhiệt độ T = 0,0): (A) Direct LLM chỉ nhận hồ sơ người dùng cùng tên món và khối lượng ước lượng (g), không có bộ máy quy tắc và không có RAG; (B) Kiến trúc lai đề xuất nhận đầy đủ tệp facts JSON từ bộ máy quy tắc tất định, hợp đồng hệ thống nghiêm cấm tạo/tính lại số liệu mới và top-3 đoạn tri thức truy xuất bằng tương đồng cosin (models/gemini-embedding-001, ngưỡng 0,45) từ kho tài liệu RAG. Tổng cộng 60 phản hồi được trích xuất tự động mọi giá trị số kèm đơn vị (kcal, g, mg, %, kg/m²); một giá trị được xem là có căn cứ khi nằm trong dung sai ±1% so với facts JSON, hằng số chuẩn RNI 2016/WHO, đầu vào hồ sơ hoặc đoạn RAG truy xuất. Chỉ báo ej = 1 nếu phản hồi thứ j chứa ít nhất một số liệu không có căn cứ, và tỷ lệ ảo giác số liệu (Hallucination Rate) được tính theo công thức (4.7) kèm khoảng tin cậy 95% Wilson và kiểm định ghép cặp McNemar chính xác:",
        style_name="Normal",
        size_pt=13.0,
    )
    p_eq47 = insert_paragraph_after(
        p_setup,
        "HR = (1 / nr) · Σ(j = 1 → nr) ej        (4.7)",
        style_name="Normal",
        bold=False,
        italic=True,
        size_pt=13.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
    )
    p_cap422 = insert_paragraph_after(
        p_eq47,
        "Bảng 4.22: Tỷ lệ phản hồi chứa số liệu không có căn cứ theo hai cấu hình khuyến nghị (nr = 30 kịch bản, 60 phản hồi)",
        style_name="Normal",
        bold=True,
        italic=False,
        size_pt=12.0,
        align=WD_ALIGN_PARAGRAPH.CENTER,
    )
    tbl_422 = insert_styled_table_after(
        doc,
        p_cap422,
        headers=[
            "Cấu hình thử nghiệm (Gemini 3.5 Flash Lite, T = 0)",
            "Phản hồi có ảo giác (Σej / nr)",
            "Tỷ lệ HR (%)",
            "Khoảng tin cậy 95% (Wilson)",
            "Số liệu sai / Tổng trích xuất",
            "Độ trễ TB / P50 / P95 (s)",
            "Các nhóm lỗi điển hình quan sát được",
        ],
        rows=[
            [
                "(A) Direct LLM (Không Rule Engine, không RAG)",
                "30 / 30",
                "100,00%",
                "[88,65%; 100,00%]",
                "180 / 389 (46,27%)",
                "2,24 / 2,08 / 2,53",
                "Sai BMR/TDEE & mục tiêu ngày (55), sai kcal bữa ăn (49), sai đa lượng P/F/C (42), sai % TDEE/RNI (19), sai Natri (14), sai khối lượng (1)",
            ],
            [
                "(B) Kiến trúc đề xuất (Facts JSON + Contract + RAG)",
                "0 / 30",
                "0,00%",
                "[0,00%; 11,35%]",
                "0 / 408 (0,00%)",
                "2,48 / 2,26 / 4,25",
                "Không phát hiện số liệu ngoài facts JSON / RNI (0/408 giá trị số được trích dẫn)",
            ],
        ],
    )
    # Insert analysis paragraph right after tbl_422
    p_4102_ana_el = OxmlElement("w:p")
    tbl_422._tbl.addnext(p_4102_ana_el)
    p_4102_ana = docx.text.paragraph.Paragraph(p_4102_ana_el, p_cap422._parent)
    p_4102_ana.style = "Normal"
    run_ana = p_4102_ana.add_run(
        "Kết quả Bảng 4.22 khẳng định hiệu quả vượt trội của kiến trúc phân tách tính toán – diễn đạt: Cấu hình (A) Direct LLM mắc lỗi ảo giác số liệu trên 100% kịch bản (30/30 phản hồi, khoảng tin cậy 95% Wilson [88,65%; 100,00%], 180/389 giá trị số sai tương đương 46,27%), phổ biến nhất là tính sai công thức BMR/TDEE (55 lỗi) và ước lượng sai năng lượng bữa ăn (49 lỗi; ví dụ đĩa cơm tấm thực tế 493,8 kcal và 364,7 mg Natri bị ước lượng thành 620–650 kcal và 650 mg Natri). Ngay cả khi nới lỏng ngưỡng dung sai lên ±2%, ±5% hay ±10%, Cấu hình (A) vẫn giữ tỷ lệ phản hồi sai lần lượt là 100,0%, 93,3% và 33,3%. Ngược lại, Cấu hình (B) đạt HR = 0,00% (0/30 phản hồi, khoảng tin cậy 95% Wilson [0,00%; 11,35%], 0/408 số liệu sai) dù trích dẫn trung bình 13,6 giá trị số/phản hồi — nhiều hơn Cấu hình (A) (13,0 số/phản hồi), chứng minh mô hình không né tránh số liệu mà trích dẫn chính xác tuyệt đối từ facts JSON (kết quả vẫn giữ nguyên 0/408 khi đối chiếu chặt chỉ với facts JSON + RNI mà bỏ qua tập số RAG). Kiểm định ghép cặp McNemar chính xác cho p = 1,863 × 10⁻⁹ (30 cặp A sai – B đúng, 0 cặp ngược lại), trong khi chi phí độ trễ trung bình chỉ tăng +0,24 giây (2,24 s → 2,48 s). Tuy nhiên, thí nghiệm này mới đánh giá tính trung thực số liệu; chất lượng tư vấn lâm sàng và mức độ hài lòng người dùng thực tế vẫn cần khảo sát thêm với chuyên gia dinh dưỡng."
    )
    run_ana.font.name = "Times New Roman"
    run_ana.font.size = Pt(13.0)

    # Renumber old Table 4.22 -> 4.23 and old Table 4.23 -> 4.24 in body and Danh muc bang
    _, p_ref_422 = find_para(doc, "Bảng 4.22 tổng kết câu trả lời định lượng")
    set_para_text_keep_style(
        p_ref_422,
        p_ref_422.text.replace("Bảng 4.22", "Bảng 4.23"),
    )
    _, p_cap_422_old = find_para(doc, "Bảng 4.22: Tổng kết câu trả lời cho tám câu hỏi nghiên cứu")
    set_para_text_keep_style(
        p_cap_422_old,
        p_cap_422_old.text.replace("Bảng 4.22:", "Bảng 4.23:"),
    )
    _, p_ref_423 = find_para(doc, "Bảng 4.23 đặt kết quả của đề tài cạnh các công trình")
    set_para_text_keep_style(
        p_ref_423,
        p_ref_423.text.replace("Bảng 4.23", "Bảng 4.24"),
    )
    _, p_cap_423_old = find_para(doc, "Bảng 4.23: Đối chiếu kết quả đề tài với các công trình")
    set_para_text_keep_style(
        p_cap_423_old,
        p_cap_423_old.text.replace("Bảng 4.23:", "Bảng 4.24:"),
    )

    # Update Danh muc bang (List of Tables)
    _, p_lot_422 = find_para(doc, "Bảng 4.22: Tổng kết câu trả lời cho tám câu hỏi nghiên cứu")
    # Note: find_para above matched the first occurrence (List of Tables!) — let's check both occurrences!
    lot_hits = [p for p in doc.paragraphs if "Tổng kết câu trả lời cho tám câu hỏi nghiên cứu" in p.text]
    for p in lot_hits:
        if "Bảng 4.22:" in p.text:
            set_para_text_keep_style(p, p.text.replace("Bảng 4.22:", "Bảng 4.23:"))
    lot_hits_23 = [p for p in doc.paragraphs if "Đối chiếu kết quả đề tài với các công trình liên quan" in p.text]
    for p in lot_hits_23:
        if "Bảng 4.23:" in p.text:
            set_para_text_keep_style(p, p.text.replace("Bảng 4.23:", "Bảng 4.24:"))

    # Insert new Bảng 4.22 entry in List of Tables right before the first "Bảng 4.23: Tổng kết câu trả lời"
    if lot_hits:
        insert_paragraph_before(
            lot_hits[0],
            "Bảng 4.22: Tỷ lệ phản hồi chứa số liệu không có căn cứ theo hai cấu hình khuyến nghị",
            size_pt=13.0,
        )
    print("[V3] Inserted Section 4.10.2, Eq (4.7), Table 4.22 & renumbered 4.23/4.24")

    # =========================================================================
    # 4. Update RQ Summary Table (now Table 4.23) & Table 5.2 (MT1-MT8)
    # =========================================================================
    _, t_rq = find_table(doc, "Câu trả lời tóm tắt có số liệu")
    # RQ4 (row 4): include resolved .pt vs .onnx forensic cause
    set_cell_text(
        t_rq.rows[4].cells[1],
        "Trên VietFood67 test, YOLO26m đạt mAP@0.50 = 0,9581 (+2,41%) và nhanh hơn 33,9% trên CPU; nhưng trên 418 ảnh thực địa, YOLOv10b vượt trội về Recall (85,5% vs 70,8% ONNX; mức 50,4% của .pt đã xác định do lỗi không tương thích cờ end2end=True Ultralytics 8.4.92) và ít FN hơn một nửa (80 vs 161) nên được chọn vận hành (chưa tách AP_small).",
        size_pt=9.5,
    )
    # RQ7 (row 7): upgrade to Đầy đủ with exact V3 metrics!
    set_cell_text(
        t_rq.rows[7].cells[1],
        "Thực nghiệm ghép cặp trên 30 kịch bản (60 phản hồi, Gemini 3.5 Flash Lite, T = 0): kiến trúc lai (facts JSON + Contract + RAG) giảm tỷ lệ ảo giác HR từ 100,00% [88,65%; 100,00%] (180/389 số liệu sai) ở Direct LLM xuống 0,00% [0,00%; 11,35%] (0/408 số liệu sai), kiểm định McNemar p = 1,863 × 10⁻⁹, độ trễ chỉ tăng +0,24 s.",
        size_pt=9.5,
    )
    set_cell_text(t_rq.rows[7].cells[2], "Mục 4.10.2; Bảng 4.22", size_pt=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
    set_cell_text(t_rq.rows[7].cells[3], "Đầy đủ", bold=True, size_pt=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)

    _, t_mt = find_table(doc, "Minh chứng đạt được")
    # MT4 (row 4)
    set_cell_text(
        t_mt.rows[4].cells[2],
        "Đánh giá trên VietFood67 test (mAP@0.50 = 0,9581) và 418 ảnh thực địa (YOLOv10b 85,5% vs YOLO26m ONNX 70,8%); đã xác định nguyên nhân lệch bản .pt (cờ end2end=True); chưa tách AP_small và chưa chạy lại bản ONNX trên VietFood67 test.",
        size_pt=9.5,
    )
    # MT7 (row 7)
    set_cell_text(
        t_mt.rows[7].cells[2],
        "Hoàn chỉnh kiến trúc cô lập facts JSON + Contract Prompt + RAG 8 tài liệu; kiểm chứng định lượng trên 30 kịch bản ghép cặp (HR giảm từ 100,00% xuống 0,00%, 0/408 số liệu sai, McNemar p = 1,863 × 10⁻⁹).",
        size_pt=9.5,
    )
    set_cell_text(t_mt.rows[7].cells[3], "Đạt", bold=True, size_pt=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
    print("[Tables] Updated RQ summary (Table 4.23) & MT summary (Table 5.2)")

    # =========================================================================
    # 5. Update Tóm tắt, Abstract, and Chapter 5 (5.6, 5.7, 5.8)
    # =========================================================================
    _, p_tt = find_para(doc, "Thực nghiệm cho thấy YOLO26m đạt mAP@0.50 = 0,958 trên tập kiểm thử VietFood67")
    set_para_text_keep_style(
        p_tt,
        "Thực nghiệm cho thấy YOLO26m đạt mAP@0.50 = 0,958 trên tập kiểm thử VietFood67, nhưng trên tập thực địa Benchmark v2 (418 ảnh / 552 đối tượng) YOLOv10b (dual-preresize) đạt Recall cao hơn rõ rệt (85,5% so với 70,8% của YOLO26m ONNX; bản PyTorch .pt tụt xuống 50,4% do không tương thích cờ end2end=True khi nạp cục bộ) nên được chọn triển khai. Trên 552 đa giác gán nhãn CVAT (418 ảnh, chạy tiến trình cô lập trên GTX 1650), MobileSAM (Config C) đạt Micro mIoU = 0,9489 (100% thành công, trung vị 182,2 ms/ảnh, 313 MiB VRAM), vượt SAM 2.1 Config C (0,9015) và FoodSAM (0,8824) trên toàn bộ 552 đối tượng (cùng kiểm định Wilcoxon p < 0,01 trên tập sàng lọc 102 đối tượng v1), đồng thời giữ sai số khối lượng hạ nguồn (64,61 g / 30,71%) sát mặt nạ chuẩn (64,86 g / 30,86%). Trên tập mở rộng 418 ảnh / 55 lớp (500 nhóm, 415 bữa cân thực), lõi 3D kết hợp MobileSAM đạt MAE = 64,51 g, MAPE = 30,70% (trọn bữa: 74,32 g, MAPE 28,82%, năng lượng 29,16%); trên phân tách độc lập 341 ảnh mới không trùng v1 (404 nhóm, 334 bữa) giữ nguyên tham số đóng băng, lõi 3D vẫn đạt MAPE = 31,97% ở cấp nhóm và 29,93% ở cấp trọn bữa (5-Fold CV chọn κ = 0,79 trên 5/5 fold, OOF MAPE = 30,89%); chế độ tự động toàn tuyến đạt MAE = 91,32 g, MAPE = 40,48%, tốc độ trung vị 2,78 giây/ảnh và 569,4 MiB VRAM trên GPU 4 GB. Phân rã sai số xác định phát hiện chi phối ở chế độ tự động (59,9%) và độ sâu/hình học 3D chi phối khi đã định vị đúng (69,0%–88,3%). Ở tầng khuyến nghị, thực nghiệm ghép cặp 30 kịch bản (60 phản hồi, Gemini 3.5 Flash Lite) chứng minh kiến trúc lai (facts JSON + hợp đồng hệ thống + RAG) giảm tỷ lệ phản hồi chứa số liệu không có căn cứ từ 100,00% (180/389 số liệu sai) ở Direct LLM xuống 0,00% (0/408 số liệu sai, kiểm định McNemar p = 1,863 × 10⁻⁹).",
    )

    _, p_abs = find_para(doc, "Experiments show that YOLO26m achieves mAP@0.50 = 0.958 on the VietFood67 test set")
    set_para_text_keep_style(
        p_abs,
        "Experiments show that YOLO26m achieves mAP@0.50 = 0.958 on the VietFood67 test set, whereas on the 418-image Benchmark v2 (552 ground-truth objects) YOLOv10b (dual-preresize) attains higher recall (85.5% vs. 70.8% for YOLO26m ONNX, with PyTorch .pt dropping to 50.4% due to an Ultralytics 8.4.92 end2end=True loading mismatch) and is selected for deployment. On 552 CVAT polygon masks (418 images, isolated GTX 1650 runs), MobileSAM (Config C) reaches micro mIoU = 0.9489 (100% success, 182.2 ms median latency, 313 MiB VRAM), outperforming SAM 2.1 Config C (0.9015) and FoodSAM (0.8824) across all 552 instances (and Wilcoxon p < 0.01 on the 102-instance v1 benchmark), while keeping downstream mass error (64.61 g / 30.71%) close to ground-truth masks (64.86 g / 30.86%). On 418 images / 55 classes (500 groups, 415 weighed meals), the 3D core with MobileSAM attains MAE = 64.51 g and MAPE = 30.70% (full-meal: 74.32 g, 28.82% mass MAPE, 29.16% energy MAPE); on the strictly disjoint 341-image new split (v2 \\ v1, 404 groups, 334 meals) with frozen parameters, it maintains 31.97% group MAPE and 29.93% full-meal MAPE (5-fold serving-grouped CV selects κ = 0.79 on 5/5 folds, OOF MAPE = 30.89%); end-to-end automation yields MAE = 91.32 g, MAPE = 40.48%, 2.78 s/image median latency, and 569.4 MiB VRAM on a 4 GB GPU. Error decomposition reveals that detection dominates end-to-end variance (59.9%), whereas depth/scale/3D geometry dominates once localized (69.0%–88.3%). For nutrition advisory, a paired 30-scenario evaluation (60 responses, Gemini 3.5 Flash Lite, T = 0) confirms that decoupling deterministic facts JSON, strict contract prompting, and RAG reduces numerical hallucination rate from 100.00% (180/389 ungrounded claims) in Direct LLM to 0.00% (0/408 claims, exact McNemar p = 1.863e-9).",
    )

    _, p_56_4 = find_para(doc, "Thứ tư, bằng chuỗi thay thế chuẩn Oracle S0–S5 (Thuật toán 4.1)")
    set_para_text_keep_style(
        p_56_4,
        "Thứ tư, bằng chuỗi thay thế chuẩn Oracle S0–S5 (Thuật toán 4.1), đề tài định lượng được sự dịch chuyển nút cổ chai sai số của toàn quy trình: ở chế độ tự động toàn tuyến, khâu phát hiện món ăn chiếm 59,9% phương sai sai số trọn bữa; khi món ăn đã được định vị đúng, độ sâu, tỷ lệ và hình học 3D chiếm 69,0%–88,3% (trong đó góc chụp chiếm ít nhất 45,3%). Đồng thời, kiến trúc khuyến nghị tách tính toán tất định (facts JSON) khỏi khâu diễn đạt bằng mô hình ngôn ngữ kết hợp hợp đồng hệ thống và RAG 8 tệp tài liệu chuẩn đã được chứng minh định lượng qua 30 kịch bản ghép cặp (60 phản hồi), giảm tỷ lệ ảo giác số liệu từ 100,00% xuống 0,00% (McNemar p = 1,863 × 10⁻⁹).",
    )

    _, p_57_2 = find_para(doc, "Thứ tư, nhiều tham số và quy tắc hình học (κ = 0,79, A1–A5, B1–C6)")
    set_para_text_keep_style(
        p_57_2,
        "Thứ tư, nhiều tham số và quy tắc hình học (κ = 0,79, A1–A5, B1–C6) được phát triển trên tập Benchmark v1/v2; mặc dù đánh giá đóng băng tham số trên phân tách độc lập 341 ảnh mới (v2 \\ v1: MAPE 31,97% cấp nhóm, 29,93% cấp bữa) và kiểm định chéo 5-Fold theo khẩu phần (5/5 fold chọn κ = 0,79, OOF MAPE = 30,89%) cho thấy tính ổn định cao, hệ thống vẫn cần được kiểm chứng bổ sung trên một tập kiểm thử hoàn toàn mới (held-out v3) thu thập sau khi chốt toàn bộ mã nguồn. Thứ năm, tuy nguyên nhân chênh lệch Recall giữa bản PyTorch (.pt, 50,4%) và ONNX (70,8%) của YOLO26m đã được làm rõ là do không tương thích cờ end2end=True giữa Ultralytics 8.4.92 và môi trường nạp cục bộ, bản ONNX chưa được đánh giá lại trực tiếp trên tập test VietFood67 và chỉ số AP_small chưa được tách riêng. Thứ sáu, lớp khuyến nghị vẫn phụ thuộc API mô hình ngôn ngữ bên ngoài; dù tỷ lệ ảo giác số liệu (HR) đã được kiểm chứng định lượng trên 30 kịch bản ghép cặp, chất lượng tư vấn lâm sàng với chuyên gia dinh dưỡng và trải nghiệm người dùng thực tế (SUS) vẫn chưa được khảo sát trên diện rộng.",
    )

    _, p_58_2 = find_para(doc, "Hướng thứ ba là hoàn thiện dữ liệu và mô hình nhận diện:")
    set_para_text_keep_style(
        p_58_2,
        "Hướng thứ ba là hoàn thiện dữ liệu và mô hình nhận diện: triển khai đo hộp đong thực nghiệm (tối thiểu 5 mẫu mỗi lớp) cho đủ 67 lớp khối lượng riêng, thu thập tập kiểm định hoàn toàn độc lập Benchmark v3 sau khi đóng băng tham số, đánh giá lại bản YOLO26m ONNX trên tập test VietFood67 (tách riêng AP_small), và tinh chỉnh mô hình phát hiện trên ảnh thực địa (kết hợp đưa suy luận YOLO lên GPU) để giảm bỏ sót món phụ nhỏ và rút ngắn độ trễ. Hướng thứ tư là triển khai ứng dụng thực tế với dịch vụ FastAPI, cơ sở dữ liệu PostgreSQL và ứng dụng di động, mở rộng đánh giá lớp khuyến nghị bằng thẩm định lâm sàng của chuyên gia dinh dưỡng và khảo sát khả năng sử dụng theo thang đo SUS với người dùng thực tế.",
    )

    doc.save(str(DOC_PATH))
    print(f"\n[SUCCESS] Saved updated master Word file -> {DOC_PATH}")


if __name__ == "__main__":
    main()
