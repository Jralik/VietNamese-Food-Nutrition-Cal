"""
Safely update Section 4.5 (Bảng 4.6, 4.7, 4.8 and accompanying prose) of
65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx with the unified 418-image /
552-instance / 55-class 3-model segmentation & downstream mass benchmark results.

Preserves all existing Word styles, fonts, table borders, and Figure/Table numbering.
Creates a full backup before modifying the file.
"""
import copy
import shutil
from pathlib import Path
import docx
from docx.text.paragraph import Paragraph
from docx.table import Table

DOCX_PATH = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\Doc\65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx")
BACKUP_PATH = DOCX_PATH.with_name(DOCX_PATH.stem + "_backup_before_3sam_v2.docx")

if not BACKUP_PATH.exists():
    shutil.copy2(DOCX_PATH, BACKUP_PATH)
    print(f"Created backup: {BACKUP_PATH}")
else:
    print(f"Backup already exists: {BACKUP_PATH}")

doc = docx.Document(str(DOCX_PATH))
body = doc.element.body

def set_cell_text_preserve_format(cell, new_text: str):
    """Replace text inside a table cell while preserving run formatting of the first run."""
    if not cell.paragraphs:
        cell.text = new_text
        return
    p0 = cell.paragraphs[0]
    # Remove extra paragraphs if any
    for extra_p in cell.paragraphs[1:]:
        extra_p._element.getparent().remove(extra_p._element)
    if p0.runs:
        p0.runs[0].text = new_text
        for r in p0.runs[1:]:
            r._element.getparent().remove(r._element)
    else:
        p0.text = new_text

def set_para_text_preserve_format(p: Paragraph, new_text: str):
    """Replace paragraph text while preserving the first run's font formatting."""
    if p.runs:
        p.runs[0].text = new_text
        for r in p.runs[1:]:
            r._element.getparent().remove(r._element)
    else:
        p.text = new_text

def clone_table_row_after(table: Table, ref_row_idx: int):
    """Deep-copy XML of row ref_row_idx and insert it immediately after ref_row_idx."""
    ref_tr = table.rows[ref_row_idx]._tr
    new_tr = copy.deepcopy(ref_tr)
    ref_tr.addnext(new_tr)
    return table.rows[ref_row_idx + 1]

# Locate Section 4.5 elements dynamically
elems = list(body)
p625 = Paragraph(elems[625], doc)
tbl46 = Table(elems[627], doc)
p628 = Paragraph(elems[628], doc)
p629 = Paragraph(elems[629], doc)
p631 = Paragraph(elems[631], doc)
tbl47 = Table(elems[633], doc)
tbl48 = Table(elems[635], doc)
p636 = Paragraph(elems[636], doc)

assert "Bảng 4.6" in p625.text, f"Unexpected p625: {p625.text[:60]}"
assert "Bảng 4.7" in p631.text, f"Unexpected p631: {p631.text[:60]}"
assert "MobileSAM" in p636.text, f"Unexpected p636: {p636.text[:60]}"

# 1. Update P625
set_para_text_preserve_format(
    p625,
    "Bảng 4.6 tổng hợp kết quả đối sánh đầy đủ cả ba ứng viên phân đoạn (MobileSAM, SAM 2.1 và FoodSAM) "
    "trên cả tập mở rộng Benchmark v2 (418 ảnh / 552 đối tượng / 55 lớp) lẫn tập đối chứng Benchmark v1 "
    "(77 ảnh / 102 đối tượng CVAT) theo các cấu hình: mặt nạ gốc Top-1 (Config A), lọc ứng viên diện tích "
    "không xói mòn hình thái học (Config C, mục 3.5) và kết hợp Erode 3×3 (Config D)."
)

# 2. Update Bảng 4.6 (tbl46)
# Update existing R1, R2 for v2 MobileSAM with complete morphology & outside-box stats
v2_ms_raw = ["v2 (552 đối tượng): MobileSAM Raw Top-1", "0,9522", "0,9546 / 0,9745", "0,5595", "99,6% / 0,52%", "0,957 / 0,957 / 0,931"]
v2_ms_c = ["v2 (552 đối tượng): MobileSAM Config C", "0,9489", "0,9501 / 0,9732", "0,5199", "100,0% / 0,18%", "0,947 / 0,951 / 0,943"]
for ci, val in enumerate(v2_ms_raw):
    set_cell_text_preserve_format(tbl46.rows[1].cells[ci], val)
for ci, val in enumerate(v2_ms_c):
    set_cell_text_preserve_format(tbl46.rows[2].cells[ci], val)

# Insert 2 new rows right after R2 for v2 SAM 2.1 and v2 FoodSAM (if not already inserted)
if "v2 (552 đối tượng): SAM 2.1" not in tbl46.rows[3].cells[0].text:
    row_fs = clone_table_row_after(tbl46, 2)
    row_s2 = clone_table_row_after(tbl46, 2)
    v2_s2_vals = ["v2 (552 đối tượng): SAM 2.1 (Raw / Config C)", "0,9075 / 0,9015", "0,9031 / 0,9449 (Raw)", "0,4783 / 0,4489", "97,5% / 97,8% (C)", "0,907 / 0,899 / 0,902"]
    v2_fs_vals = ["v2 (552 đối tượng): FoodSAM (Raw / Erode 3×3)", "0,8824 / 0,8820", "0,8724 / 0,9292", "0,3475 / 0,3526", "96,0% / 0,40%", "0,837 / 0,893 / 0,906"]
    for ci, val in enumerate(v2_s2_vals):
        set_cell_text_preserve_format(row_s2.cells[ci], val)
    for ci, val in enumerate(v2_fs_vals):
        set_cell_text_preserve_format(row_fs.cells[ci], val)

# 3. Update P628 & P629
set_para_text_preserve_format(
    p628,
    "Ưu thế thống kê của MobileSAM và lý giải với SAM 2.1, FoodSAM: kiểm định cặp Wilcoxon trên 102 mẫu v1 "
    "xác nhận MobileSAM cao hơn SAM 2.1 ở cả mIoU (W = 1.632,5; p = 9,06 × 10⁻⁴) và Boundary IoU "
    "(W = 1.691,0; p = 1,79 × 10⁻³), đồng thời cao hơn FoodSAM ở mIoU (W = 1.668,5; p = 2,12 × 10⁻³). "
    "Khi mở rộng đánh giá cả ba mô hình lên toàn bộ Benchmark v2 (418 ảnh / 552 đối tượng / 55 lớp), ưu thế này "
    "tiếp tục được khẳng định trên cả ba nhóm hình thái: MobileSAM Config C đạt Micro mIoU = 0,9489 (Raw 0,9522), "
    "vượt SAM 2.1 Config C (0,9015; Raw 0,9075) khoảng +4,5–4,7 điểm % và vượt FoodSAM Raw (0,8824) khoảng "
    "+6,7–7,0 điểm %. Đặc biệt ở nhóm món khô trên đĩa (315 mẫu v2), MobileSAM đạt 0,9514 so với 0,8992 của SAM 2.1 "
    "(do nhánh Top-1 của SAM 2.1 có tới 49,5% mẫu hụt dưới 2/3 hộp trên v2), còn ở nhóm món nước trong tô (131 mẫu v2), "
    "FoodSAM tụt xuống 0,8369 (BIoU chỉ 0,2329) vì lưới điểm AMG dễ bị thủng mặt nạ trên mặt nước dùng phản chiếu."
)

set_para_text_preserve_format(
    p629,
    "Hiệu quả của bộ lọc ứng viên (Config C) và lý do loại Erode 3×3: bộ lọc ứng viên diện tích (giữ ứng viên "
    "≥ 2/3 hộp và chọn nhỏ nhất) triệt tiêu hoàn toàn mặt nạ tràn quá 95% hộp (0,0% trên MobileSAM v2), đồng thời "
    "nâng tỷ lệ thành công (IoU ≥ 0,50) của MobileSAM trên 552 đối tượng v2 từ 99,6% lên 100,0% (552/552) và giảm "
    "tỷ lệ hụt diện tích của SAM 2.1 từ 49,5% xuống 30,4%. Ngược lại, phép xói mòn Erode 3×3 trên tập 552 mẫu v2 "
    "tiếp tục làm giảm Boundary IoU ở cả MobileSAM (0,5595 → 0,5487) lẫn SAM 2.1 (0,4783 → 0,4565) và làm tăng tỷ lệ "
    "hụt diện tích do bào mòn chi tiết sợi mảnh, khẳng định quyết định loại bỏ Erode 3×3 là hoàn toàn nhất quán."
)

# 4. Update P631 & Bảng 4.7 (tbl47)
set_para_text_preserve_format(
    p631,
    "Bảng 4.7 báo cáo thời gian suy luận và bộ nhớ đỉnh đo độc lập trong tiến trình cô lập trên GTX 1650 4 GB "
    "cho cả ba mô hình trên cả 77 ảnh v1 lẫn toàn bộ 418 ảnh v2, còn Bảng 4.8 phân rã kết quả liên chuỗi Tình huống B "
    "(YOLO Box Prompt) trên cả 102 đối tượng v1 và 552 đối tượng v2 cho cả ba ứng viên phân đoạn."
)

tbl47_rows = [
    ["Chỉ tiêu đo lường", "SAM 2.1 (v1 / v2: 418 ảnh)", "MobileSAM (v1 / v2: 418 ảnh)", "FoodSAM (v1 / v2: 418 ảnh)"],
    ["Mã hóa ảnh / Giải mã + ghép", "318,6 / 17,5 ms (v1)\n349,9 / 27,0 ms (v2)", "102,2 / 18,7 ms (v1)\n118,4 / 37,4 ms (v2)", "4.117,3 / 2.193,9 ms (v1)\n4.453,5 / 2.619,9 ms (v2)"],
    ["Tiền xử lý / Hậu xử lý mặt nạ", "1,4 / 58,4 ms (v1)\n2,2 / 29,4 ms (v2)", "16,4 / 143,7 ms (v1)\n26,8 / 143,2 ms (v2)", "0,0* / 15,2 ms (v1)\n0,0* / 18,3 ms (v2)"],
    ["Tổng thời gian (TB ± SD)", "395,8 ± 62,7 ms (v1)\n408,5 ± 132,8 ms (v2)", "280,9 ± 249,8 ms (v1)\n325,8 ± 422,1 ms (v2)", "6.326,4 ± 1.684,6 ms (v1)\n7.091,7 ± 2.113,4 ms (v2)"],
    ["Trung vị P50 / Phân vị P95", "371,7 / 462,3 ms (v1)\n368,7 / 686,7 ms (v2)", "187,1 / 780,0 ms (v1)\n182,2 / 1.028,3 ms (v2)", "5.629,1 / 10.161,9 ms (v1)\n6.238,1 / 11.636,4 ms (v2)"],
    ["Peak VRAM / RAM / OOM", "623,4 MiB (v1 & v2)\n0 / 418 OOM (0%)", "313,2 MiB (v1 & v2)\n0 / 418 OOM (0%)", "2.418,0 (v1) / 1.594,7 MiB (v2)\n0 / 418 OOM (0%)"],
]
for ri, rvals in enumerate(tbl47_rows):
    for ci, val in enumerate(rvals):
        set_cell_text_preserve_format(tbl47.rows[ri].cells[ci], val)

# 5. Update Bảng 4.8 (tbl48)
tbl48_rows = [
    ["Trường hợp ghép cặp (IoU ≥ 0,50)", "Số GT (v1 / v2)", "Hộp YOLO (v1 / v2)", "mIoU MobileSAM (v1 / v2)", "mIoU SAM 2.1 / FoodSAM (v1 | v2)"],
    ["TH1: đúng vị trí, đúng lớp", "87 / 368 (66,7%)", "87 / 368", "0,9218 / 0,9385", "0,8501 / 0,8503 (v1) | 0,8922 / 0,8734 (v2)"],
    ["TH2: đúng vị trí, sai lớp", "10 / 104 (18,8%)", "10 / 104", "0,9286 / 0,9150", "0,9044 / 0,8702 (v1) | 0,8753 / 0,8546 (v2)"],
    ["TH3: bỏ sót đối tượng (FN)", "5 / 80 (14,5%)", "0 / 0", "-", "- (FoodSAM phục hồi 4/5 v1)"],
    ["TH4: hộp thừa (FP)", "0 / 0", "15 / 63", "-", "-"],
    ["Tổng cộng / Hoàn thành E2E", "102 / 552", "112 / 535", "85,3% (v1) / 66,7% (v2)", "81,4% / 79,4% (v1) | 65,6% / 63,4% (v2)"],
]
for ri, rvals in enumerate(tbl48_rows):
    for ci, val in enumerate(rvals):
        set_cell_text_preserve_format(tbl48.rows[ri].cells[ci], val)

# 6. Update P636 with hardware + E2E + downstream mass impact of all 3 SAMs on 418 images
set_para_text_preserve_format(
    p636,
    "Trên toàn bộ 418 ảnh v2, MobileSAM đạt tốc độ nhanh nhất (trung vị P50 = 182,2 ms, trung bình 325,8 ms — "
    "nhanh gấp 2,0 lần trung vị của SAM 2.1 và 21,8 lần FoodSAM 7.091,7 ms) và Peak VRAM thấp nhất (313,2 MiB, "
    "chỉ bằng 1/2 SAM 2.1 và 1/5 FoodSAM 1.594,7 MiB), với 0/418 ca OOM ở cả ba mô hình. Ở đánh giá liên chuỗi "
    "YOLO → Phân đoạn trên 552 đối tượng v2 (tỷ lệ định vị YOLO 85,5%, TH1 = 368, TH2 = 104), MobileSAM tiếp tục "
    "dẫn đầu về cả mIoU (TH1 = 0,9385; TH2 = 0,9150) lẫn tỷ lệ hoàn thành toàn chuỗi (66,7% = 368/552 so với 65,6% "
    "của SAM 2.1 và 63,4% của FoodSAM). Quan trọng hơn, khi kết nối trực tiếp mặt nạ của cả ba mô hình vào lõi "
    "tính thể tích–khối lượng A1–C6 + ArUco trên 500 nhóm món và 409 bữa Full-Meal (đáp ứng trọn vẹn Mục tiêu 5), "
    "MobileSAM Config C đạt MAE = 64,61 g / MAPE = 30,71% (r = 0,930; Full-Meal 29,06% / 74,79 g) — gần như trùng "
    "khít mặt nạ thủ công GT Polygon (64,86 g / 30,86%; Full-Meal 28,94% / 74,80 g), vượt trội rõ rệt so với SAM 2.1 "
    "Config C (72,16 g / 32,80%, r = 0,914; Full-Meal 31,42% / 83,69 g) và FoodSAM Raw (87,08 g / 36,03%, r = 0,879; "
    "Full-Meal 34,13% / 100,81 g). Do đó, MobileSAM (Config C) được chọn làm mô hình phân đoạn mặc định và SAM 2.1 "
    "làm phương án dự phòng."
)

doc.save(str(DOCX_PATH))
print(f"Successfully updated Section 4.5 in: {DOCX_PATH}")
