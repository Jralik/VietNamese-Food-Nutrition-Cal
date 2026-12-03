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
---

# 🇻🇳 FoodDetector VN — Nhánh Hugging Face (Gradio + ZeroGPU + Qwen3.5)

Nhánh **`huggingface`** được tối ưu riêng để chạy trọn vẹn trên **Hugging Face Spaces (Gradio 6 + ZeroGPU)** với đầy đủ tính năng như bản Streamlit tại nhánh `main`:

- **Thể trạng & Phiếu PDF cá nhân**: Tính BMI, BMR (Mifflin-St Jeor), TDEE, RNI 2016/RDA, biểu đồ dự báo cân nặng 12 tuần và xuất **Phiếu dinh dưỡng PDF**.
- **Quét món ăn 3D (1 ảnh & Đa góc chụp Multi-View Median)**: `YOLOv10b` + tùy chọn Ensemble `YOLO26m ONNX`, phân đoạn `MobileSAM / SAM2`, ước lượng độ sâu `Depth Anything V2` & quy đổi khẩu phần theo marker `ArUco 30 mm`.
- **Tư vấn Dinh dưỡng AI (`Qwen/Qwen3.5-4B` trên ZeroGPU)**: Chạy trực tiếp trên `@spaces.GPU` khi Space dùng ZeroGPU, tự động fallback sang **Hugging Face Inference API (`HF_TOKEN`) / Gemini (`GEMINI_API_KEY`) / OpenRouter / Cerebras / Cloudflare / Ollama Local / Rule Engine** khi chạy trên CPU.

## Chạy thử bản Hugging Face dưới Local
```powershell
python app.py
```

## Cấu hình biến môi trường (Secrets trên Hugging Face Space)
Tất cả đều tùy chọn — nếu Space bật **ZeroGPU**, Qwen3.5 sẽ chạy trực tiếp trên GPU của Space; nếu chạy **CPU Basic** hoặc muốn dùng API đám mây, thêm 1 trong các Secret sau:
- `HF_TOKEN`: gọi Hugging Face Inference API (`Qwen/Qwen2.5-72B-Instruct`)
- `GEMINI_API_KEY`: gọi Google Gemini
- `OPENROUTER_API_KEY` / `CEREBRAS_API_KEY` / `CLOUDFLARE_API_TOKEN`
- `QDRANT_URL` + `QDRANT_API_KEY`: bật RAG tra cứu kiến thức dinh dưỡng (tùy chọn).
