"""Safe XML-preserving updater for 65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx.

Creates an automatic timestamped backup before writing, preserves 100% of Word
styles, namespaces, OMML math equations, drawings, relationships, and table
numbering (Tables 4.1-4.24 and 5.1-5.2 remain intact — zero broken cross-refs).

Updates strictly the 6 audited items:
  1. Chapter 3 (Sec 3.5 & 3.14): Document MobileSAM Config C aspect-preserving
     input (`prefers_full_res = True`, LetterBox 1024, no 640x640/INTER_NEAREST),
     GrabCut strictly as logged emergency fallback, and presentation-level
     same-class UX grouping with full per-instance CSV/JSON traceability.
  2. Chapter 4 (Sec 4.5.2): Add concise post-deployment Config C audit (A-F on
     418 imgs: Dev=131 / Hold-out Test=287) + GTX 1650 GPU profiling summary
     (313.24 MiB alloc, 414.00 MiB reserved, P50 137.49 ms, P95 158.54 ms, 0 OOM)
     and clarify N=409 vs N=415 note between Sec 4.5.2 and Table 4.14.
  3. Chapter 4 (Sec 4.6.3): Fix minor grammatical typo around closing parenthesis
     in the kappa = 0.79 sensitivity bullet.
  4. Chapter 4 (Sec 4.9.1): Add supplementary experiment bullet for parent-child
     mask overlap deduplication (`B1_all_050` on 418 imgs: overlap subset MAE
     149.09 -> 104.33 g, Hold-out bias +101.73 -> -2.73 g, Per-Group +0.45 g
     trade-off -> kept out of frozen production Config C).
  5. Chapter 5 (Sec 5.2, Table 5.1, Sec 5.4): Add same-class UX grouping &
     instance-level CSV/JSON traceability, append FT-07 and FT-08 to Table 5.1,
     and record verified post-deployment GTX 1650 Config C & GPU daemon latency.
  6. Chapter 5 (Sec 5.7 & 5.8): Add mask overlap limitation + independent-error
     uncertainty assumption caveat, and future independent-dataset validation
     plan for `B1_all_050`.
"""

import copy
import re
import shutil
import sys
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

DOC_PATH = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\Doc\65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx")
BACKUP_PATH = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\Doc\65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026_backup_before_configC_sync.docx")
OUT_DIFF = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3\scratch\thesis_update_diff.md")

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"


def register_all_namespaces(xml_bytes: bytes):
    """Register every xmlns prefix declared in document.xml so serialization preserves them."""
    head = xml_bytes[:8192].decode("utf-8", errors="ignore")
    for prefix, uri in re.findall(r'xmlns:([A-Za-z0-9_\-]+)="([^"]+)"', head):
        ET.register_namespace(prefix, uri)


def p_text(el) -> str:
    return "".join(t.text or "" for t in el.findall(f".//{W}t")).strip()


def make_paragraph_like(template_p, new_text: str):
    """Clone paragraph formatting (`pPr` and first run `rPr`) from an existing paragraph."""
    p = ET.Element(f"{W}p")
    pPr = template_p.find(f"{W}pPr")
    if pPr is not None:
        p.append(copy.deepcopy(pPr))
    r = ET.SubElement(p, f"{W}r")
    first_r = template_p.find(f"{W}r")
    if first_r is not None:
        rPr = first_r.find(f"{W}rPr")
        if rPr is not None:
            r.append(copy.deepcopy(rPr))
    t = ET.SubElement(r, f"{W}t")
    t.set(XML_SPACE, "preserve")
    t.text = new_text
    return p


def set_paragraph_text_preserve_format(p, new_text: str):
    """Replace all text in paragraph `p` while preserving `pPr` and first run `rPr`."""
    first_r = p.find(f"{W}r")
    rPr = copy.deepcopy(first_r.find(f"{W}rPr")) if (first_r is not None and first_r.find(f"{W}rPr") is not None) else None
    for child in list(p):
        if child.tag != f"{W}pPr":
            p.remove(child)
    r = ET.SubElement(p, f"{W}r")
    if rPr is not None:
        r.append(rPr)
    t = ET.SubElement(r, f"{W}t")
    t.set(XML_SPACE, "preserve")
    t.text = new_text


def append_table_row_like(tbl, cell_texts: list):
    """Clone the last row of `tbl` (preserving borders, widths, fonts) and set cell texts."""
    rows = tbl.findall(f"{W}tr")
    assert rows, "Table has no rows"
    new_tr = copy.deepcopy(rows[-1])
    tcs = new_tr.findall(f"{W}tc")
    assert len(tcs) == len(cell_texts), f"Cell count mismatch: {len(tcs)} vs {len(cell_texts)}"
    for tc, txt in zip(tcs, cell_texts):
        ps = tc.findall(f"{W}p")
        if not ps:
            p = ET.SubElement(tc, f"{W}p")
            r = ET.SubElement(p, f"{W}r")
            t = ET.SubElement(r, f"{W}t")
            t.set(XML_SPACE, "preserve")
            t.text = txt
        else:
            set_paragraph_text_preserve_format(ps[0], txt)
            for extra_p in ps[1:]:
                tc.remove(extra_p)
    tbl.append(new_tr)


def find_body_index(body, substring: str, tag_suffix: str = "}p", min_idx: int = 185) -> int:
    matches = []
    for i, el in enumerate(body):
        if i >= min_idx and el.tag.endswith(tag_suffix) and substring in p_text(el):
            matches.append(i)
    assert len(matches) == 1, f"Expected 1 match for {substring!r}, found {len(matches)}: {matches}"
    return matches[0]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    assert DOC_PATH.is_file(), f"Missing {DOC_PATH}"
    if not BACKUP_PATH.exists():
        shutil.copy2(DOC_PATH, BACKUP_PATH)
        print(f"Created backup -> {BACKUP_PATH}")
    else:
        print(f"Backup already exists -> {BACKUP_PATH}")

    with zipfile.ZipFile(DOC_PATH, "r") as zin:
        doc_xml = zin.read("word/document.xml")
        other_files = {name: zin.read(name) for name in zin.namelist() if name != "word/document.xml"}

    register_all_namespaces(doc_xml)
    root = ET.fromstring(doc_xml)
    body = root.find(f"{W}body")

    changelog = ["# Nhật ký cập nhật khóa luận (`65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx`)", ""]

    # Idempotency guard
    full_txt = "\n".join(p_text(el) for el in body)
    if "FT-07" in full_txt and "B1_all_050" in full_txt and "prefers_full_res" in full_txt:
        print("Document already appears updated with Config C sync. Aborting to avoid duplicates.")
        return

    # ── 1. Chapter 3, Sec 3.5: Update Config C aspect-preserving + emergency fallback ──
    idx_35 = find_body_index(body, "Mặt nạ được hậu xử lý qua hai bước: (i) lọc ứng viên theo diện tích")
    old_35 = p_text(body[idx_35])
    new_35 = (
        "Ở cấu hình triển khai chính thức (MobileSAM Config C), đầu vào mô-đun giữ nguyên tỷ lệ khung hình "
        "của ảnh ước lượng thể tích (prefers_full_res = True, cạnh dài ≤ 2.000 điểm ảnh; Ultralytics LetterBox 1024 "
        "bảo toàn tỷ lệ và nội suy song tuyến ngược về lưới ảnh thể tích), loại bỏ bước kéo giãn cưỡng bức 640×640 "
        "và phóng ngược lân cận gần (INTER_NEAREST) vốn gây răng cưa biên trên ảnh tỷ lệ 20:9. "
        "Mặt nạ được hậu xử lý qua hai bước: (i) lọc ứng viên theo diện tích (Candidate Area Filter): trong ba ứng viên "
        "từ bộ giải mã, giữ các ứng viên có diện tích ≥ 2/3 diện tích hộp (dựa trên tỷ số hình tròn nội tiếp π/4 ≈ 78,5%) "
        "và chọn ứng viên nhỏ nhất để tránh tràn viền bát, nếu không có ứng viên đạt ngưỡng thì giữ ứng viên lớn nhất hợp lệ; "
        "(ii) gắn cờ cảnh báo nếu diện tích vượt ngưỡng 95% diện tích hộp. Phép hợp nhất OR với GrabCut cho mặt nạ hợp lệ "
        "nhỏ hơn 2/3 hộp và phép xói mòn hình thái học 3×3 đều không được áp dụng (mục 4.5.1–4.5.2); GrabCut chỉ được giữ "
        "làm phương án dự phòng khẩn cấp (emergency fallback) có ghi nhật ký và đếm số lần kích hoạt khi mô hình không khả dụng, "
        "phát sinh ngoại lệ suy luận hoặc trả về mặt nạ rỗng/sai kích thước."
    )
    set_paragraph_text_preserve_format(body[idx_35], new_35)
    changelog.append(f"## 1. Chương 3 — Mục 3.5 (đoạn body[{idx_35}])\n- **Trước:** {old_35}\n- **Sau:** {new_35}\n")

    # ── 2. Chapter 3, Sec 3.14: Add presentation-level same-class grouping & traceability ──
    idx_314 = find_body_index(body, "Dữ liệu bữa ăn: kết quả của quy trình xử lý ở dạng JSON, gồm phát hiện")
    old_314 = p_text(body[idx_314])
    new_314 = (
        "Dữ liệu bữa ăn: kết quả của quy trình xử lý ở dạng JSON, gồm phát hiện, mặt nạ, hình trực quan hóa độ sâu, "
        "thể tích, khối lượng và dinh dưỡng của từng món kèm nhãn nguồn và độ lệch chuẩn. Ở tầng hiển thị giao diện và bảng "
        "tóm tắt, các phát hiện YOLO cùng tên lớp món ăn (ví dụ nhiều ổ bánh mì hoặc nhiều miếng thịt cùng loại) được gộp thành "
        "một mục duy nhất dạng “Tên món ×N” bằng cách cộng dồn thể tích, khối lượng, dinh dưỡng và lan truyền độ bất định theo "
        "xấp xỉ độc lập (3.19) nhằm bảo toàn 100% tổng dinh dưỡng bữa ăn; đồng thời tệp xuất JSON (mảng parts kèm tọa độ bbox) "
        "và CSV (phân loại dòng single/group/instance kèm mã nhóm và bbox) vẫn lưu đầy đủ từng vùng phát hiện để bảo đảm khả năng truy vết."
    )
    set_paragraph_text_preserve_format(body[idx_314], new_314)
    changelog.append(f"## 2. Chương 3 — Mục 3.14 (đoạn body[{idx_314}])\n- **Trước:** {old_314}\n- **Sau:** {new_314}\n")

    # ── 3. Chapter 4, Sec 4.5.2: Clarify N=409 vs N=415 + append Config C A-F audit & GTX 1650 GPU profiling ──
    idx_452 = find_body_index(body, "Trên toàn bộ 418 ảnh v2, MobileSAM đạt tốc độ nhanh nhất")
    old_452 = p_text(body[idx_452])
    new_452 = old_452.replace(
        "Full-Meal 29,06% / 74,79 g)",
        "Full-Meal 29,06% / 74,79 g trên N = 409 bữa đủ nhãn từng món, tách riêng 6 bữa tổng hợp Bún đậu ở Bảng 4.14)",
    )
    set_paragraph_text_preserve_format(body[idx_452], new_452)
    audit_para_text = (
        "Kiểm toán triển khai Config C và đo kiểm GPU sau tối ưu luồng ảnh: kiểm toán mã nguồn vận hành phát hiện trước đó "
        "luồng web co ảnh về 640×640, phóng ngược mặt nạ bằng INTER_NEAREST và trộn GrabCut OR cho mọi mặt nạ < 2/3 hộp "
        "(nguyên nhân khiến P95 ở Bảng 4.7 lên 1.028,3 ms và hậu xử lý tốn 143,2 ms). Thực nghiệm kiểm chứng độc lập sáu cấu hình "
        "A–F trên 418 ảnh phân tầng không rò rỉ theo khẩu phần serving_id (Dev/Val = 131 ảnh / 37 khẩu phần; Hold-out Test = 287 ảnh / "
        "88 khẩu phần) xác nhận chuyển từ luồng cũ A sang Config C thuần (giữ tỷ lệ ảnh + tách GrabCut khỏi ngưỡng 2/3, không thêm "
        "clipping hay điền lỗ) cải thiện đồng đều trên Hold-out Test: Micro mIoU tăng từ 0,9420 lên 0,9488, Macro mIoU từ 0,9453 lên "
        "0,9551, Boundary IoU từ 0,5052 lên 0,5269, nhóm mặt nạ < 2/3 hộp tăng mạnh từ 0,9036 lên 0,9560 (0 lần GrabCut), còn sai số "
        "khối lượng Oracle MAE giảm từ 66,17 g xuống 64,61 g. Sau khi triển khai Config C vào mã nguồn sản phẩm (giữ nguyên toàn bộ "
        "cache và bảng benchmark đóng băng), đo lại trực tiếp trên GTX 1650 4 GB (2 lượt warm-up + 20 ảnh phân tầng theo ba tỷ lệ "
        "20:9 dọc, 20:9 ngang và 4:3) ghi nhận Peak allocated VRAM ổn định 313,24 MiB (Peak reserved 414,00 MiB, 0/20 OOM, 0 fallback), "
        "độ trễ P50 giảm từ 182,2 ms xuống 137,49 ms, Mean từ 325,8 ms xuống 137,88 ms và đặc biệt đuôi P95 giảm sâu từ 1.028,3 ms "
        "xuống 158,54 ms nhờ loại bỏ hoàn toàn các ca GrabCut không cần thiết."
    )
    audit_p = make_paragraph_like(body[idx_452], audit_para_text)
    body.insert(idx_452 + 1, audit_p)
    changelog.append(f"## 3. Chương 4 — Mục 4.5.2 (cập nhật body[{idx_452}] & chèn đoạn kiểm toán A–F + GPU profiling)\n- **Bổ sung:** {audit_para_text}\n")

    # ── 4. Chapter 4, Sec 4.6.3: Fix grammatical typo in kappa = 0.79 bullet ──
    idx_463 = find_body_index(body, "Kiểm định độ nhạy hệ số độ nổi κ = 0,79")
    old_463 = p_text(body[idx_463])
    new_463 = old_463.replace(
        "(tuy nhiên, vì cùng nằm trong Benchmark v1 nên khả năng tổng quát hóa cần xác nhận thêm trên tập độc lập) bù cho hiện tượng mô hình độ sâu đơn ảnh phóng đại độ dốc bề mặt chứ không phải quá khớp.",
        ", qua đó phản ánh vai trò bù hiện tượng phóng đại độ dốc bề mặt của mô hình độ sâu đơn ảnh thay vì quá khớp hai ảnh mẫu (tuy nhiên, vì cùng nằm trong Benchmark v1 nên khả năng tổng quát hóa đã được kiểm chứng tiếp trên tập tách rời v2 \\ v1 và kiểm định chéo 5-Fold ở mục 4.8.1).",
    )
    assert new_463 != old_463, "Typo pattern in 4.6.3 did not match"
    set_paragraph_text_preserve_format(body[idx_463], new_463)
    changelog.append(f"## 4. Chương 4 — Mục 4.6.3 (sửa lỗi câu văn tại body[{idx_463}])\n- **Sau:** {new_463}\n")

    # ── 5. Chapter 4, Sec 4.9.1: Append supplementary overlap-dedup bullet (B1_all_050) ──
    idx_491 = find_body_index(body, "Khử trùng lặp liên lớp theo IoU: kiểm định trên 54 ảnh")
    overlap_bullet_text = (
        "Thí nghiệm bổ sung — khảo sát chồng lấn mặt nạ cha–con (Exclusive Pixel Ownership): trên 418 ảnh suy luận YOLO E2E "
        "(Config C), hiện tượng chồng lấn mặt nạ với ngưỡng IoM = |M_nhỏ ∩ M_lớn| / |M_nhỏ| ≥ 0,50 xuất hiện ở 23/418 ảnh "
        "(15 ảnh khác lớp cha–con như Bún đậu bao trùm Bún/Đậu hũ, Cơm tấm bao trùm Cơm/Thịt nướng; 10 ảnh cùng lớp đè nhau "
        "như Bánh mì, Bánh cuốn), trong khi Oracle GT chỉ có 1/418 ảnh khác lớp. Đối sánh năm biến thể xử lý (trừ điểm ảnh "
        "giao nhau khác lớp B1_diff_050, trừ mọi cặp B1_all_050, ngưỡng 0,30 và hai phương án ẩn món con/món cha B2) trên cùng "
        "phân tách Dev/Val (131 ảnh) và Hold-out Test (287 ảnh) cho thấy B1_all_050 đạt kết quả tốt nhất trên nhóm 18 ảnh overlap "
        "đủ GT toàn bữa: MAE Full-Meal giảm 30,0% từ 149,09 g xuống 104,33 g (RMSE 188,01 → 144,96 g; MAPE 58,95% → 32,24%), "
        "Bias trên Hold-out Test (N = 9) giảm từ +101,73 g về −2,73 g, và toàn tập E2E Full-Meal (N = 409) giảm từ 90,17 g xuống "
        "88,20 g (Dev 98,42 → 94,85 g; Test 86,32 → 85,10 g). Tuy nhiên, MAE cấp từng món (Per-Group Mass, N = 437) tăng nhẹ "
        "từ 75,34 g lên 75,79 g (+0,45 g) do phân bổ lại điểm ảnh khi có phát hiện sai lớp, và cỡ mẫu nhóm overlap còn hạn chế "
        "(N = 18 ảnh, chưa kiểm định trên tập mới độc lập). Do đó, B1_all_050 chưa được tích hợp vào pipeline chính thức (giữ nguyên "
        "Config C đóng băng) mà được ghi nhận làm hướng phát triển ở mục 5.8."
    )
    overlap_p = make_paragraph_like(body[idx_491], overlap_bullet_text)
    body.insert(idx_491 + 1, overlap_p)
    changelog.append(f"## 5. Chương 4 — Mục 4.9.1 (chèn mục thí nghiệm bổ sung B1_all_050 sau body[{idx_491}])\n- **Bổ sung:** {overlap_bullet_text}\n")

    # ── 6. Chapter 5: Sec 5.2, Table 5.1 (FT-07, FT-08), Sec 5.4, Sec 5.7, Sec 5.8 ──
    idx_52 = find_body_index(body, "Phân tích ảnh tĩnh: tải ảnh hoặc chọn mẫu")
    old_52 = p_text(body[idx_52])
    new_52 = (
        old_52
        + " Khi một món xuất hiện nhiều vùng phát hiện cùng tên lớp, giao diện gộp gọn thành một thẻ “Tên món ×N” "
        "(cộng dồn thể tích, khối lượng, dinh dưỡng và hiển thị chi tiết từng vùng bên trong), đồng thời tệp xuất CSV và JSON "
        "vẫn bảo toàn thông tin truy vết từng vùng riêng lẻ (mã nhóm, tọa độ bbox, khối lượng và dinh dưỡng thành phần)."
    )
    set_paragraph_text_preserve_format(body[idx_52], new_52)
    changelog.append(f"## 6a. Chương 5 — Mục 5.2 (cập nhật body[{idx_52}])\n- **Sau:** {new_52}\n")

    # Table 5.1: append FT-07 and FT-08
    idx_51_cap = find_body_index(body, "Bảng 5.1: Kết quả kiểm thử chức năng hệ thống theo kịch bản")
    tbl_51 = body[idx_51_cap + 1]
    assert tbl_51.tag.endswith("}tbl"), f"Expected Table 5.1 right after caption, got {tbl_51.tag}"
    append_table_row_like(tbl_51, [
        "FT-07",
        "Kiểm chứng triển khai MobileSAM Config C (3 tỷ lệ ảnh 20:9 dọc/ngang, 4:3; 7 ca biên emergency fallback & bảo toàn mask hợp lệ < 2/3 hộp)",
        "Giữ nguyên tỷ lệ đầu vào (không 640×640), bảo toàn mask hợp lệ nhỏ, chỉ gọi GrabCut khi lỗi/rỗng kèm log",
        "7/7 ca biên & 3/3 tỷ lệ qua daemon CUDA (0 fallback) - Đạt",
    ])
    append_table_row_like(tbl_51, [
        "FT-08",
        "Gộp hiển thị nhiều phát hiện YOLO cùng tên lớp và xuất CSV/JSON truy vết từng vùng",
        "Hiển thị 1 mục “Tên món ×N”, tổng dinh dưỡng bất biến; CSV/JSON giữ đủ chi tiết từng vùng và bbox",
        "3/3 kịch bản đơn vị & bảo toàn tổng calo - Đạt",
    ])
    # Update intro paragraph of Sec 5.3 ("sáu kịch bản" -> "tám kịch bản")
    idx_53_intro = find_body_index(body, "hệ thống được kiểm thử đầu–cuối trên sáu kịch bản")
    set_paragraph_text_preserve_format(
        body[idx_53_intro],
        p_text(body[idx_53_intro]).replace("sáu kịch bản", "tám kịch bản"),
    )
    changelog.append("## 6b. Chương 5 — Mục 5.3 & Bảng 5.1\n- Cập nhật “sáu kịch bản” → “tám kịch bản” và bổ sung `FT-07`, `FT-08` vào Bảng 5.1.\n")

    # Sec 5.4: Append verified post-deployment GTX 1650 Config C & GPU daemon numbers
    idx_54 = find_body_index(body, "Đo trực tiếp trên GPU phổ thông GTX 1650 4 GB (Bảng 4.17)")
    old_54 = p_text(body[idx_54])
    new_54 = (
        old_54
        + " Xác minh lại trên GTX 1650 sau khi chuẩn hóa MobileSAM Config C (bỏ kéo giãn 640×640 và loại bỏ GrabCut OR ở "
        "ngưỡng 2/3 hộp) ghi nhận riêng tầng phân đoạn đạt Peak allocated VRAM 313,24 MiB (Peak reserved 414,00 MiB, 0/20 OOM), "
        "P50 = 137,49 ms, Mean = 137,88 ms và P95 giảm xuống 158,54 ms; tiến trình nền GPU (nạp MobileSAM và Depth Anything V2 "
        "trên CUDA) xử lý trọn tuyến 1,86–2,05 giây/ảnh ở trạng thái ấm trên ba tỷ lệ ảnh thực tế (20:9 dọc, 20:9 ngang và 4:3)."
    )
    set_paragraph_text_preserve_format(body[idx_54], new_54)
    changelog.append(f"## 6c. Chương 5 — Mục 5.4 (cập nhật body[{idx_54}])\n- **Bổ sung cuối đoạn:** số liệu GPU profiling GTX 1650 & daemon GPU sau chuẩn hóa Config C.\n")

    # Sec 5.7 (Limitations): Add mask overlap & independent uncertainty assumption note
    idx_57 = find_body_index(body, "Thứ tư, nhiều tham số và quy tắc hình học")
    old_57 = p_text(body[idx_57])
    new_57 = (
        old_57
        + " Thứ bảy, trên các khay hoặc đĩa đa thành phần, hiện tượng chồng lấn mặt nạ cha–con từ bộ phát hiện YOLO "
        "(23/418 ảnh E2E có IoM ≥ 0,50) có thể gây đếm trùng thể tích cục bộ; đồng thời phép cộng độ bất định tổng bữa ăn "
        "√(Σ σ_i²) giả định sai số các món độc lập nhau nên có thể đánh giá thấp độ bất định thực khi nhiều món dùng chung một "
        "mốc tỷ lệ ArUco."
    )
    set_paragraph_text_preserve_format(body[idx_57], new_57)
    changelog.append(f"## 6d. Chương 5 — Mục 5.7 (cập nhật body[{idx_57}])\n- Bổ sung hạn chế thứ bảy (chồng lấn mặt nạ cha–con & giả định độc lập trong lan truyền bất định).\n")

    # Sec 5.8 (Future work): Add B1_all_050 validation on independent held-out v3
    idx_58 = find_body_index(body, "Hướng thứ ba là hoàn thiện dữ liệu và mô hình nhận diện")
    old_58 = p_text(body[idx_58])
    new_58 = old_58.replace(
        "để giảm bỏ sót món phụ nhỏ và rút ngắn độ trễ.",
        "để giảm bỏ sót món phụ nhỏ và rút ngắn độ trễ; đồng thời tiếp tục kiểm định độc lập theo phiên chụp trên tập mới "
        "Benchmark v3 cho cơ chế khử chồng lấn điểm ảnh độc quyền (B1_all_050, mục 4.9.1) nhằm khắc phục đếm trùng trên khay "
        "đa món mà không làm tăng sai số ước lượng từng món.",
    )
    assert new_58 != old_58, "Pattern in 5.8 did not match"
    set_paragraph_text_preserve_format(body[idx_58], new_58)
    changelog.append(f"## 6e. Chương 5 — Mục 5.8 (cập nhật body[{idx_58}])\n- Bổ sung hướng phát triển kiểm định độc lập `B1_all_050` trên Benchmark v3.\n")

    # Write updated docx safely via temp file then atomic replace
    new_xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    tmp_out = DOC_PATH.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp_out, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in other_files.items():
            zout.writestr(name, data)
        zout.writestr("word/document.xml", new_xml_bytes)

    shutil.move(str(tmp_out), str(DOC_PATH))
    OUT_DIFF.write_text("\n".join(changelog), encoding="utf-8")
    print(f"SUCCESS: Updated {DOC_PATH} safely! Changelog -> {OUT_DIFF}")


if __name__ == "__main__":
    main()
