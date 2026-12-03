---
title: FoodDetector VN
emoji: 🍜
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: '3.12'
app_file: app.py
pinned: false
suggested_hardware: zero-a10g
models:
  - minhunhooo/vietfood67-object-detection
  - Qwen/Qwen3.5-4B
  - depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf
tags:
  - vietnamese-food
  - object-detection
  - yolov10
  - yolo26
  - sam2
  - depth-estimation
  - nutrition
  - qwen3.5
  - gradio
---

# 🍜 FoodDetector VN — Vietnamese Food Detection, 3D Portion & Nutrition AI

[![GitHub Repository](https://img.shields.io/badge/GitHub-VietNamese--Food--Nutrition--Cal-181717?style=for-the-badge&logo=github)](https://github.com/Jralik/VietNamese-Food-Nutrition-Cal)
[![Detection Weights](https://img.shields.io/badge/HF_Models-vietfood67--object--detection-FEC51C?style=for-the-badge&logo=huggingface)](https://huggingface.co/minhunhooo/vietfood67-object-detection)
[![Advisory LLM](https://img.shields.io/badge/Advisory-Qwen3.5--4B%20ZeroGPU-FF8A3D?style=for-the-badge&logo=huggingface)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Gradio](https://img.shields.io/badge/Gradio-6.33-4ADE80?style=for-the-badge&logo=gradio)](https://www.gradio.app/)

**FoodDetector VN** is an end-to-end 3D Vision + Nutrition AI system for recognizing **68 Vietnamese food classes**, estimating real portion weights ($g$) from monocular or multi-view meal photos calibrated with **ArUco 30 mm** markers, evaluating daily intake against **RNI 2016 / TDEE**, and delivering grounded Vietnamese dietary guidance powered by **[`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)** on **Hugging Face ZeroGPU**.

---

## ✨ Full Feature Set

| Tab | Capabilities |
|---|---|
| **🧬 Thể trạng (Health Profile & PDF)** | Computes **BMI**, **BMR** (Mifflin-St Jeor), **TDEE**, macro targets, **12-week Plotly weight projection**, and exports a personalized A4 **Vietnamese Nutrition Profile PDF**. |
| **🍜 Quét món ăn (3D Meal Scan)** | **Single-Image** & **Multi-View Median (2–5 angles)** estimation using `YOLOv10b` + optional `YOLO26m ONNX` Ensemble, `MobileSAM / SAM 2`, `Depth Anything V2`, ArUco 30 mm geometry calibration, traffic-light nutrient chips, and **JPG / CSV / JSON** exports. |
| **💬 Tư vấn dinh dưỡng (AI Advisor)** | Runs **`Qwen/Qwen3.5-4B`** on **ZeroGPU (`@spaces.GPU`)**; automatically deducts scanned meals from daily TDEE/Protein budget and suggests authentic dishes from the **NIN 2017** Vietnamese Food Composition Table without fabricating dishes. |
| **📖 Về mô hình & 📘 Hướng dẫn** | Architecture flow, full 68-class VietFood67 lookup table, photography best practices, and option definitions. |

---

## 🧩 Models & Architecture

| Stage | Model / Component | Source |
|---|---|---|
| **Object Detection** | `YOLOv10b` (primary) + `YOLO26m ONNX` (optional WBF Ensemble) | [`minhunhooo/vietfood67-object-detection`](https://huggingface.co/minhunhooo/vietfood67-object-detection) |
| **Segmentation** | `MobileSAM` (TinyViT, fast default) / `SAM 2.1` | Ultralytics / Meta SAM 2 |
| **Metric Depth & Scale** | `Depth Anything V2 Metric-Indoor-Small` + ArUco `DICT_4X4_50` (30 mm) `solvePnP` | [`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf) |
| **Nutrition Advisory LLM** | `Qwen/Qwen3.5-4B` (`enable_thinking=False` on ZeroGPU) | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) |

### Evaluation Benchmarks (Frozen Thesis Ground Truth)
- **Val split (`YOLO26m`)**: `mAP@0.50 = 0.951` · `mAP@0.50:0.95 = 0.829` (6,602 images / 11,582 instances).
- **Real-photo holdout (54 real weighed meals, `conf=0.30`)**: Production **`YOLOv10b`** achieves **Recall 0.811** (60/74 targets), **0-box 0/54**; Mass MAPE ≈ **44.9%** (matched-only).

---

## ⚙️ Dual Deployment Architecture (Online Demo + Local Dev)

- **Online Demo (`huggingface` branch — this Space)**: Gradio 6 + ZeroGPU running **`Qwen/Qwen3.5-4B`** directly on Hugging Face GPUs (`app.py`).
- **Local Development (`main` branch — [GitHub](https://github.com/Jralik/VietNamese-Food-Nutrition-Cal))**: Streamlit (`main.py`) + local Ollama for zero-cost offline feature testing.

### Optional Environment Variables / Secrets (`Settings → Variables and secrets`)
No API keys are required when ZeroGPU is active; optional fallbacks include:
- `HF_TOKEN` — Hugging Face Inference Router fallback
- `GEMINI_API_KEY` / `OPENROUTER_API_KEY` / `CEREBRAS_API_KEY` / `CLOUDFLARE_API_TOKEN`
- `QDRANT_URL` + `QDRANT_API_KEY` — Optional RAG vector knowledge store

> ⚠️ **Medical Disclaimer**: Portion estimates and nutrient values are for reference only and do not substitute clinical diagnosis or medical dietary prescriptions.
