"""Unit tests for semantic parent-ingredient absorption + same-class UX grouping."""

import math
import sys
from pathlib import Path

import av  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from class_names import class_names
from utils import (
    COMPOSITE_DISH_INGREDIENTS,
    _absorb_contained_ingredients,
    _group_yolo_entries_by_class,
    _resolve_ui_scale_mode,
)


def _entry(
    cname,
    conf,
    cal,
    prot,
    mass=None,
    mass_std=None,
    vol=None,
    cal_std=None,
    warns=None,
    level="high",
    method="aruco_calibrated",
    bbox=(10, 20, 100, 120),
):
    has_v = mass is not None
    return {
        "class_name": cname,
        "conf": conf,
        "serving": f"khẩu phần ước lượng {mass:.0f} ± {mass_std:.0f} g" if has_v else "reference serving",
        "nutrition": {"Calories": cal, "Protein": prot, "Fat": 5.0, "Carbs": 20.0, "Saturates": 1.0, "Sugar": 2.0, "Salt": 0.5},
        "nutrition_std": {"Calories": cal_std, "Protein": 1.5} if cal_std is not None else None,
        "has_volume": has_v,
        "volume_cm3": vol,
        "mass_g": mass,
        "mass_std_g": mass_std,
        "confidence_level": level if has_v else None,
        "estimation_method": method if has_v else "",
        "warnings": list(warns or []),
        "thumb_html": f"<img src='{cname}_{conf}'/>",
        "bbox": list(bbox),
    }


def main():
    # 0. Verify every class name in COMPOSITE_DISH_INGREDIENTS exists verbatim in class_names.py
    valid_names = {c["name"] for c in class_names}
    for parent_cls, children in COMPOSITE_DISH_INGREDIENTS.items():
        assert parent_cls in valid_names, f"Unknown parent class: {parent_cls}"
        for ch_cls in children:
            assert ch_cls in valid_names, f"Unknown child class {ch_cls} under {parent_cls}"

    # 1. Single detection stays untouched
    single = [_entry("Pho (Vietnamese noodle soup)", 93, 587.0, 39.1, 783.0, 102.0, 824.0, 77.0)]
    g1 = _group_yolo_entries_by_class(_absorb_contained_ingredients(single))
    assert len(g1) == 1
    assert g1[0]["display_name"] == "Pho (Vietnamese noodle soup)"
    assert g1[0]["count"] == 1

    # 2. Same-class grouping preserves order, sums, std propagation, and bbox traceability
    mixed = [
        _entry("Banh mi (Vietnamese baguette sandwich)", 96, 300.0, 10.0, 110.0, 15.0, 220.0, 30.0, warns=["w1", "w2"], level="high", bbox=(10, 10, 100, 100)),
        _entry("Trung (Egg)", 82, 78.0, 6.0, 50.0, 8.0, 48.0, 10.0, level="medium", bbox=(200, 10, 260, 80)),
        _entry("Banh mi (Vietnamese baguette sandwich)", 84, 240.0, 8.0, 90.0, 20.0, 180.0, 40.0, warns=["w2", "w3"], level="medium", bbox=(300, 10, 390, 100)),
    ]
    g2 = _group_yolo_entries_by_class(_absorb_contained_ingredients(mixed))
    assert len(g2) == 2
    assert g2[0]["display_name"] == "Banh mi (Vietnamese baguette sandwich) ×2"
    assert math.isclose(g2[0]["mass_g"], 200.0, abs_tol=1e-6)
    assert math.isclose(g2[0]["mass_std_g"], 25.0, abs_tol=1e-6)
    assert math.isclose(g2[0]["nutrition"]["Calories"], 540.0, abs_tol=1e-6)
    assert math.isclose(g2[0]["nutrition_std"]["Calories"], 50.0, abs_tol=1e-6)
    assert g2[0]["warnings"] == ["w1", "w2", "w3"]
    assert len(g2[0]["parts"]) == 2
    assert g2[0]["parts"][0]["bbox"] == [10, 10, 100, 100]

    # 3. Bun mam + Heo quay INSIDE bowl + Rau OUTSIDE plate (exact Image 1 case!)
    bun_mam_scene = [
        _entry("Bun mam (Fermented fish noodle soup)", 99, 520.0, 30.0, 650.0, 80.0, 680.0, 60.0, bbox=(300, 150, 620, 480)),
        _entry("Heo quay (Roast pork)", 44, 150.0, 12.0, 50.0, 8.0, 45.0, 15.0, bbox=(420, 300, 520, 360)),  # 100% inside Bun mam
        _entry("Rau (Vegetables)", 53, 22.0, 1.5, 85.0, 12.0, 120.0, 4.0, bbox=(650, 200, 860, 450)),  # 0% overlap (separate plate)
    ]
    active_bm = _absorb_contained_ingredients(bun_mam_scene)
    assert len(active_bm) == 2, f"Expected Bun mam + Rau, got {[e['class_name'] for e in active_bm]}"
    assert active_bm[0]["class_name"] == "Bun mam (Fermented fish noodle soup)"
    assert active_bm[1]["class_name"] == "Rau (Vegetables)"
    assert len(active_bm[0]["contained_ingredients"]) == 1
    assert active_bm[0]["contained_ingredients"][0]["class_name"] == "Heo quay (Roast pork)"
    assert active_bm[0]["contained_ingredients"][0]["containment"] == 1.0
    # Total calories must NOT double-count Heo quay!
    assert math.isclose(sum(e["nutrition"]["Calories"] for e in active_bm), 542.0, abs_tol=1e-6)

    # 4. Bun dau tray containing Bun + Dau hu (exact Image 2 case!)
    bun_dau_scene = [
        _entry("Bun dau (Vermicelli with tofu)", 34, 650.0, 32.0, 480.0, 65.0, 540.0, 70.0, bbox=(100, 200, 900, 700)),
        _entry("Bun (Rice vermicelli)", 89, 210.0, 4.0, 180.0, 22.0, 220.0, 25.0, bbox=(550, 220, 890, 480)),
        _entry("Dau hu (Tofu)", 36, 160.0, 14.0, 130.0, 18.0, 150.0, 20.0, bbox=(110, 440, 600, 690)),
    ]
    active_bd = _absorb_contained_ingredients(bun_dau_scene)
    assert len(active_bd) == 1
    assert active_bd[0]["class_name"] == "Bun dau (Vermicelli with tofu)"
    assert {c["class_name"] for c in active_bd[0]["contained_ingredients"]} == {
        "Bun (Rice vermicelli)",
        "Dau hu (Tofu)",
    }

    # 5. Side dishes placed separately (Bo kho + Banh mi + Rau; Bun + Bun cha) must NEVER merge!
    side_scene = [
        _entry("Bo kho (Beef stew)", 97, 380.0, 25.0, 400.0, 50.0, 420.0, 45.0, bbox=(450, 500, 650, 950)),
        _entry("Banh mi (Vietnamese baguette sandwich)", 93, 250.0, 8.0, 95.0, 12.0, 210.0, 30.0, bbox=(520, 80, 680, 490)),
        _entry("Rau (Vegetables)", 92, 20.0, 1.0, 70.0, 10.0, 100.0, 3.0, bbox=(150, 70, 440, 580)),
    ]
    active_side = _absorb_contained_ingredients(side_scene)
    assert len(active_side) == 3

    # 6. Safety guard: reference-only parent must NEVER swallow a volume-estimated child
    unsafe_scene = [
        _entry("Bun dau (Vermicelli with tofu)", 34, 650.0, 32.0, bbox=(100, 200, 900, 700)),  # no volume
        _entry("Bun (Rice vermicelli)", 89, 210.0, 4.0, 180.0, 22.0, 220.0, 25.0, bbox=(550, 220, 890, 480)),  # has volume
    ]
    active_safe = _absorb_contained_ingredients(unsafe_scene)
    assert len(active_safe) == 2

    # 7. Scale-source UI guard (FT-02 / Section 3.8): only aruco_marker & checkerboard allow volume
    class _DummyScale:
        def __init__(self, src):
            self.scale_source = src

    class _DummyVolRes:
        def __init__(self, src):
            self.scale_result = _DummyScale(src)
            self.estimations = ["est1"]
            self.suppressed_dishes = []

    src_ok, ests_ok, _ = _resolve_ui_scale_mode(_DummyVolRes("aruco_marker"))
    assert src_ok == "aruco_marker" and ests_ok == ["est1"]
    src_cb, ests_cb, _ = _resolve_ui_scale_mode(_DummyVolRes("checkerboard"))
    assert src_cb == "checkerboard" and ests_cb == ["est1"]
    src_fb, ests_fb, _ = _resolve_ui_scale_mode(_DummyVolRes("plate_heuristic"))
    assert src_fb == "reference_serving_fallback" and ests_fb == []

    print("ALL SEMANTIC CONTAINMENT, SCALE FALLBACK & UX GROUPING UNIT TESTS PASS (8/8 scenarios)")


if __name__ == "__main__":
    main()
