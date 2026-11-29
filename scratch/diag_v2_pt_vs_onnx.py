"""
V2 Diagnostic: Why did YOLO26m best.pt (50.36% LocRec) and best.onnx (70.83% LocRec)
differ by 20.47 percentage points on the exact same 418 images and dual-preresize code?

Inspects:
  1. Checkpoint metadata & file hashes/timestamps/architectures of best.pt vs best.onnx
  2. ONNX graph input/output shapes, end2end flag, opset, metadata
  3. Direct box-by-box & score comparison on 30 real images (raw predict vs dual_preresize,
     RGB vs BGR, conf=0.05 vs conf=0.30, letterbox vs stretch)
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.modules["pyarrow"] = None
import av  # noqa: F401
import numpy as np
import onnx
import torch
from PIL import Image, ImageOps

ROOT = Path(r"d:\Document\Year4_Semester1\KhoaLuanTotNghiep\FoodDetector-2 - V3")
sys.path.insert(0, str(ROOT))
from ultralytics import YOLO
from utils import predict_with_dual_preresize

PT_PATH = ROOT / "model" / "yolov26" / "best.pt"
ONNX_PATH = ROOT / "model" / "yolov26" / "best.onnx"
MP_PATH = ROOT / "scratch" / "gt_mapping_v2_verified.json"

print("=== 1. FILE & CHECKPOINT METADATA ===")
for p in (PT_PATH, ONNX_PATH):
    st = p.stat()
    print(f"  {p.name:12s} | size={st.st_size/1e6:.2f} MB | mtime={st.st_mtime}")

ckpt = torch.load(str(PT_PATH), map_location="cpu", weights_only=False)
print("\n[best.pt keys]:", list(ckpt.keys()))
print("  epoch:", ckpt.get("epoch"), "| best_fitness:", ckpt.get("best_fitness"), "| date:", ckpt.get("date"))
print("  train_args:", {k: ckpt.get("train_args", {}).get(k) for k in ("model", "imgsz", "epochs", "batch", "optimizer", "lr0", "data")})
pt_model_obj = ckpt.get("model")
if pt_model_obj is not None:
    print("  pt yaml:", getattr(pt_model_obj, "yaml", {}).get("yaml_file", "N/A"))
    print("  pt nc:", getattr(pt_model_obj, "nc", None), "| names count:", len(getattr(pt_model_obj, "names", {})))
    m_head = pt_model_obj.model[-1] if hasattr(pt_model_obj, "model") else None
    print("  pt head class:", type(m_head).__name__, "| end2end:", getattr(m_head, "end2end", None))

om = onnx.load(str(ONNX_PATH))
print("\n[best.onnx metadata]:")
print("  ir_version:", om.ir_version, "| producer:", om.producer_name, om.producer_version)
for prop in om.metadata_props:
    v = prop.value if len(prop.value) < 160 else prop.value[:160] + "..."
    print(f"  meta[{prop.key}] = {v}")
print("  inputs :", [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in om.graph.input])
print("  outputs:", [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in om.graph.output])

print("\n=== 2. DIRECT INFERENCE COMPARISON ON 30 IMAGES ===")
mp = json.loads(MP_PATH.read_text(encoding="utf-8"))
inst_by_file = defaultdict(list)
for x in mp["instances"]:
    inst_by_file[x["file_name"]].append(x)
sample_files = sorted(inst_by_file.keys())[::14][:30]

m_pt = YOLO(str(PT_PATH), task="detect")
m_pt.overrides["device"] = "cpu"
m_onnx = YOLO(str(ONNX_PATH), task="detect")

pt_dual_n = onnx_dual_n = pt_raw_n = onnx_raw_n = 0
pt_dual_005 = onnx_dual_005 = 0
pt_confs, onnx_confs = [], []
disagree_examples = []

for fn in sample_files:
    img_path = inst_by_file[fn][0]["image_path"]
    pil_img = ImageOps.exif_transpose(Image.open(img_path))

    # A. Standard Ultralytics predict (single letterbox) @0.30
    r_pt_raw = m_pt.predict(pil_img, conf=0.30, imgsz=640, verbose=False, device="cpu")[0]
    r_ox_raw = m_onnx.predict(pil_img, conf=0.30, imgsz=640, verbose=False)[0]
    pt_raw_n += len(r_pt_raw.boxes)
    onnx_raw_n += len(r_ox_raw.boxes)

    # B. Dual-preresize @0.30 (exact eval_yolo26_v2_418.py path)
    r_pt_d = predict_with_dual_preresize(m_pt, pil_img, conf=0.30)[0]
    r_ox_d = predict_with_dual_preresize(m_onnx, pil_img, conf=0.30)[0]
    pt_dual_n += len(r_pt_d.boxes)
    onnx_dual_n += len(r_ox_d.boxes)
    pt_confs.extend([float(b.conf[0]) for b in r_pt_d.boxes])
    onnx_confs.extend([float(b.conf[0]) for b in r_ox_d.boxes])

    # C. Standard Ultralytics predict @0.05 to check if boxes exist at lower conf
    r_pt_005 = m_pt.predict(pil_img, conf=0.05, imgsz=640, verbose=False, device="cpu")[0]
    r_ox_005 = m_onnx.predict(pil_img, conf=0.05, imgsz=640, verbose=False)[0]
    pt_dual_005 += len(r_pt_005.boxes)
    onnx_dual_005 += len(r_ox_005.boxes)

    if len(r_pt_raw.boxes) != len(r_ox_raw.boxes) and len(disagree_examples) < 10:
        pt_top = [(int(b.cls[0]), round(float(b.conf[0]), 3)) for b in r_pt_005.boxes[:3]]
        ox_top = [(int(b.cls[0]), round(float(b.conf[0]), 3)) for b in r_ox_005.boxes[:3]]
        disagree_examples.append((fn, len(r_pt_raw.boxes), len(r_ox_raw.boxes), pt_top, ox_top))

print(f"On {len(sample_files)} sampled real images:")
print(f"  Standard predict @0.30 : best.pt = {pt_raw_n} boxes | best.onnx = {onnx_raw_n} boxes")
print(f"  Dual-preresize   @0.30 : best.pt = {pt_dual_n} boxes | best.onnx = {onnx_dual_n} boxes")
print(f"  Standard predict @0.05 : best.pt = {pt_dual_005} boxes | best.onnx = {onnx_dual_005} boxes")
print(f"  Mean conf @0.30 (dual) : best.pt = {np.mean(pt_confs) if pt_confs else 0:.3f} | best.onnx = {np.mean(onnx_confs) if onnx_confs else 0:.3f}")
print("\nSample disagreements (fn | pt@0.30 vs onnx@0.30 | top3@0.05 pt vs onnx):")
for fn, n1, n2, t1, t2 in disagree_examples:
    print(f"  {fn:26s} | pt={n1} vs onnx={n2} | pt_top={t1} | onnx_top={t2}")
