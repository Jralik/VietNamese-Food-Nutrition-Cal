---
title: FoodDetector VN
emoji: 🍜
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.14.0
app_file: app.py
pinned: false
suggested_hardware: zero-a10g
models:
  - Qwen/Qwen3.5-4B
  - depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf
tags:
  - vietnamese-food
  - object-detection
  - yolov10
  - sam2
  - depth-estimation
  - nutrition
  - qwen3.5
  - gradio
---

# 🍜 FoodDetector VN — Vietnamese Food Detection, 3D Portion & Nutrition AI

[![GitHub Repository](https://img.shields.io/badge/GitHub-VietNamese--Food--Nutrition--Cal-181717?style=for-the-badge&logo=github)](https://github.com/Jralik/VietNamese-Food-Nutrition-Cal)
[![Gradio](https://img.shields.io/badge/Gradio-6.14.0-FF7C00?style=for-the-badge&logo=gradio)](https://www.gradio.app/)
[![LLM](https://img.shields.io/badge/Advisory-Qwen3.5--4B%20ZeroGPU-FEC51C?style=for-the-badge)](https://huggingface.co/Qwen/Qwen3.5-4B)
[![Dataset](https://img.shields.io/badge/VietFood67-68%20Classes%20%7C%20mAP50%200.951-4ADE80?style=for-the-badge)](https://github.com/Jralik/VietNamese-Food-Nutrition-Cal)

**FoodDetector VN** is a dual-stream (3D Vision + Deterministic Nutrition Engine + LLM) system for recognizing **68 Vietnamese food categories**, estimating physical portion mass ($g$) from monocular or multi-view images calibrated with **ArUco 30 mm** markers, evaluating meal balance against **RNI 2016 / TDEE**, and providing grounded meal advice powered by **[`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)** on **Hugging Face ZeroGPU**.

---

## ✨ Key Capabilities

| Tab | Features |
|---|---|
| **🧬 Thể trạng (Profile & PDF)** | Calculate **BMI**, **BMR** (Mifflin-St Jeor), **TDEE**, macro targets, **12-week Plotly weight projection**, and export a personalized A4 **Vietnamese Nutrition Profile PDF**. |
| **🍜 Quét món ăn (3D Meal Scan)** | **Single-Image** & **Multi-View Median (2–5 angles)** scanning with `YOLOv10b` (+ optional `YOLO26m ONNX` WBF Ensemble), `MobileSAM / SAM 2`, `Depth Anything V2`, ArUco 30 mm scale calibration, traffic-light nutrient chips, and **JPG / CSV / JSON** exports. |
| **💬 Tư vấn dinh dưỡng (AI Advisor)** | Runs **`Qwen/Qwen3.5-4B`** directly on **Hugging Face ZeroGPU (`@spaces.GPU`)**; subtracts scanned meals from daily TDEE/Protein budget and recommends verified dishes from the **NIN 2017** database (no hallucinated dish combinations). |
| **📖 Về mô hình & 📘 Hướng dẫn** | Interactive 4-step pipeline overview, complete 68-class VietFood67 reference table, photography tips, and option guide. |

---

## 🧩 Production Pipeline Architecture

1. **Food Detection**: `YOLOv10b` (production) + optional dual-model WBF Ensemble (`YOLOv10b` + `YOLO26m ONNX`), dual-preresize anti-aliasing, cross-class duplicate suppression, and composite-dish ingredient absorption.
2. **Segmentation**: `MobileSAM` (TinyViT, fast default) or `SAM 2.1` (`Hiera-Small`) box-prompted foreground extraction.
3. **Metric Depth & Scale Recovery**: `Depth Anything V2 Metric-Indoor-Small` anchored via **ArUco `DICT_4X4_50` (30 mm)** / checkerboard `solvePnP` geometry. Automatically falls back safely to NIN canonical reference servings when no physical marker is detected.
4. **Rule-Based Nutrition & LLM Grounding**: Computes exact macronutrients/micronutrients from the **Vietnamese Food Composition Table (NIN 2017)** and injects deterministic targets into **`Qwen/Qwen3.5-4B`** (with `enable_thinking=False` for crisp Vietnamese output).

---

## ⚙️ Deployment & Dual Workflow (Cloud + Local)

- **Online Demo (`huggingface` branch — Gradio 6 + ZeroGPU)**: Public access via Hugging Face Spaces running `app.py` + `Qwen/Qwen3.5-4B` on ZeroGPU.
- **Local Development (`main` branch — Streamlit + Ollama)**: Run `streamlit run main.py` locally for feature testing without consuming cloud quotas.

### Optional Space Secrets (`Settings → Variables and secrets`)
If running on **CPU Basic** or when ZeroGPU daily quota is reached, configure any one of the following as an automatic fallback:
- `HF_TOKEN` — Hugging Face Inference Router
- `GEMINI_API_KEY` — Google Gemini fallback
- `OPENROUTER_API_KEY` / `CEREBRAS_API_KEY` / `CLOUDFLARE_API_TOKEN`
- `HF_DETECTION_REPO` — Optional HF Model repo ID hosting `YOLOv10b_VietFood67_SGD_new_bigger.pt` & `best.onnx`
- `QDRANT_URL` + `QDRANT_API_KEY` — Optional RAG knowledge base

> ⚠️ **Medical Disclaimer**: Nutritional estimates and portion masses are for reference only (frozen benchmark real-photo mass MAPE ≈ 45% across dishes) and do not replace clinical diagnosis or dietary prescription.
