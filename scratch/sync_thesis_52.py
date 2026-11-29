"""Sync Sec 5.2 and FT-08 in 65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx."""

import copy
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{W_NS}}}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
DOC_P = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\Doc\65_BaoCaoKLTN_KhanhLoi_MinhHung_22-11-2026.docx")


def ptxt(el):
    return "".join(t.text or "" for t in el.findall(f".//{W}t")).strip()


def set_p(p, txt):
    r0 = p.find(f"{W}r")
    rPr = copy.deepcopy(r0.find(f"{W}rPr")) if (r0 is not None and r0.find(f"{W}rPr") is not None) else None
    for ch in list(p):
        if ch.tag != f"{W}pPr":
            p.remove(ch)
    r = ET.SubElement(p, f"{W}r")
    if rPr is not None:
        r.append(rPr)
    t = ET.SubElement(r, f"{W}t")
    t.set(XML_SPACE, "preserve")
    t.text = txt


def main():
    with zipfile.ZipFile(DOC_P, "r") as zin:
        raw_xml = zin.read("word/document.xml")
        others = {n: zin.read(n) for n in zin.namelist() if n != "word/document.xml"}

    for pref, uri in re.findall(r'xmlns:([A-Za-z0-9_\-]+)="([^"]+)"', raw_xml[:8192].decode("utf-8", "ignore")):
        if not re.fullmatch(r"ns\d+", pref):
            ET.register_namespace(pref, uri)

    root = ET.fromstring(raw_xml)
    body = root.find(f"{W}body")

    updated_52 = False
    updated_ft8 = False
    for i, el in enumerate(body):
        if i >= 185 and el.tag.endswith("}p") and "Phân tích ảnh tĩnh: tải ảnh hoặc chọn mẫu" in ptxt(el):
            cur = ptxt(el)
            if "gộp nguyên liệu nằm gọn" not in cur:
                set_p(
                    el,
                    cur
                    + " Ngoài ra, ở tầng hiển thị giao diện (tách bạch với đánh giá lõi Chương 4), các nguyên liệu "
                    "nằm lọt ≥ 70% bên trong hộp giới hạn của món tổng hợp tương ứng (như thịt heo quay trong tô bún mắm "
                    "hoặc bún/đậu hũ trong khay bún đậu) được tính gộp vào món cha kèm chú thích minh bạch và dòng truy vết "
                    "contained trong CSV/JSON nhằm tránh đếm trùng khi sử dụng thực tế; khi ảnh không có marker ArUco hoặc "
                    "bảng bàn cờ, giao diện chuyển về chế độ khẩu phần tham chiếu chuẩn (reference_serving_fallback) kèm cảnh báo.",
                )
                updated_52 = True
            else:
                updated_52 = True
        if i >= 185 and el.tag.endswith("}tbl"):
            for tr in el.findall(f"{W}tr"):
                tcs = tr.findall(f"{W}tc")
                if tcs and ptxt(tcs[0]) == "FT-08":
                    set_p(
                        tcs[1].find(f"{W}p"),
                        "Gộp hiển thị phát hiện cùng lớp, gộp nguyên liệu nằm gọn (≥ 70%) trong món tổng hợp và khóa reference_serving_fallback khi thiếu ArUco",
                    )
                    set_p(
                        tcs[2].find(f"{W}p"),
                        "Hiển thị 1 mục “Tên món ×N” hoặc gộp nguyên liệu trong món cha, không đếm trùng; CSV/JSON truy vết instance/contained; thiếu ArUco chuyển khẩu phần chuẩn",
                    )
                    set_p(
                        tcs[3].find(f"{W}p"),
                        "8/8 kịch bản đơn vị & kiểm toán 14/418 ca ngữ nghĩa (0 gộp nhầm) - Đạt",
                    )
                    updated_ft8 = True

    assert updated_52 and updated_ft8, f"Update flags: 52={updated_52}, ft8={updated_ft8}"
    tmp = DOC_P.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for n, d in others.items():
            zout.writestr(n, d)
        zout.writestr("word/document.xml", ET.tostring(root, encoding="utf-8", xml_declaration=True))
    shutil.move(str(tmp), str(DOC_P))

    with zipfile.ZipFile(DOC_P) as zchk:
        assert zchk.testzip() is None
        ET.fromstring(zchk.read("word/document.xml"))
    print("THESIS SEC 5.2 & FT-08 SYNCED AND VERIFIED OK!")


if __name__ == "__main__":
    main()
