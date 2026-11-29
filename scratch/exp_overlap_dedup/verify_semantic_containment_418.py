"""Quick read-only audit of Semantic Parent-Ingredient Containment on all 418 benchmark images."""

import json
import sys
from pathlib import Path

import av  # noqa: F401

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))

from utils import _absorb_contained_ingredients

YOLO_PATH = ROOT / "scratch" / "bench_cache_v2" / "yolo_detections.json"
OUT_PATH = ROOT / "scratch" / "exp_overlap_dedup" / "semantic_containment_audit_418.json"


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    yolo_data = json.loads(YOLO_PATH.read_text(encoding="utf-8"))
    triggered = []
    for fn, rec in sorted(yolo_data.items()):
        preds = rec.get("preds") or []
        if len(preds) <= 1:
            continue
        entries = [
            {
                "class_name": p["class_name"],
                "conf": int(round(float(p["confidence"]) * 100)),
                "bbox": p["bbox_xyxy"],
                "has_volume": True,
                "nutrition": {"Calories": 100.0},
            }
            for p in preds
        ]
        active = _absorb_contained_ingredients(entries, containment_thr=0.70)
        if len(active) < len(entries):
            absorbed_summary = []
            for a in active:
                for ci in a.get("contained_ingredients") or []:
                    absorbed_summary.append(
                        f"{ci['class_name'].split('(')[0].strip()} ({ci['conf']}%) -> "
                        f"{a['class_name'].split('(')[0].strip()} ({a['conf']}%) [cont={ci['containment']:.2f}]"
                    )
            triggered.append({
                "file_name": fn,
                "raw_count": len(entries),
                "active_count": len(active),
                "absorbed": absorbed_summary,
            })

    OUT_PATH.write_text(json.dumps({"total_images": len(yolo_data), "triggered_count": len(triggered), "cases": triggered}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Semantic containment (thr=0.70) triggered on {len(triggered)}/{len(yolo_data)} images:")
    for c in triggered:
        print(f"  - {c['file_name']}: " + "; ".join(c["absorbed"]))


if __name__ == "__main__":
    main()
