# Báo Cáo Thực Nghiệm V3 (`RQ7` — Mục 4.10.2, Bảng 4.22, Công thức 4.7)
## Đánh Giá Định Lượng Khả Năng Chống Ảo Giác Số Liệu Dinh Dưỡng (Direct LLM vs. Hybrid Rule Engine + Contract Prompt + RAG)

---

### 1. Thiết Lập Thực Nghiệm (Khớp Chính Xác Quy Trình Mục 4.10.2)

- **Mô hình ngôn ngữ dùng chung cho cả 2 cấu hình:** `models/gemini-3.5-flash-lite`, cố định nhiệt độ `T = 0.0` (để loại bỏ biến thiên ngẫu nhiên do lấy mẫu).
- **Tập kịch bản thử nghiệm ($n_r = 30$ kịch bản ghép cặp):** $10$ hồ sơ người dùng đa dạng (biến thiên giới tính Nam/Nữ, độ tuổi `21–50`, BMI từ thiếu cân `17.5` đến béo phì độ 1 `31.2`, mức độ vận động từ `sedentary` đến `very_active`, mục tiêu `lose` / `maintain` / `gain`) $\times$ $3$ bữa ăn thực tế trích xuất trực tiếp từ đầu ra pipeline (`MobileSAM Config C + VolumeNutritionEstimator`) trên Benchmark v2 (`418` ảnh):
  1. **`M1_BunBoHue`** (`BunBoHue1 (1).jpg`): Bún bò Huế (`759.1 g`) + Rau (`83.5 g`) — Tổng `706.6 kcal`, `P/F/C = 44.5 / 26.8 / 71.1 g`, `Na = 1189.6 mg` (kích hoạt cảnh báo `SODIUM_OVER_HALF_DAILY_LIMIT` & `MACRO_PROFILE_OUTSIDE_REFERENCE_RANGE`).
  2. **`M2_ComSuon`** (`com-suon1 (5).jpg`): Cơm tấm (`267.6 g`) + Canh (`149.4 g`) — Tổng `493.8 kcal`, `P/F/C = 22.4 / 15.2 / 69.4 g`, `Na = 364.7 mg`.
  3. **`M3_HomeCook14`** (`HomeCook14 (2).jpg`): Cơm (`275.1 g`) + Thịt bò (`145.4 g`) + Chả (`70.0 g`) — Tổng `655.2 kcal`, `P/F/C = 47.7 / 14.7 / 79.7 g`, `Na = 124.3 mg`.
- **Hai cấu hình đối chứng (60 phản hồi):**
  - **Cấu hình (A) — Direct LLM (không Rule Engine, không RAG):** chỉ nhận hồ sơ người dùng và danh sách món ăn kèm khối lượng ước lượng (`g`), yêu cầu đánh giá trực tiếp dinh dưỡng, BMR/TDEE, tỷ lệ đáp ứng và cảnh báo.
  - **Cấu hình (B) — Kiến trúc lai đề xuất (Rule Engine JSON + Contract Prompt + RAG):** nhận `Structured Nutrition Facts JSON` từ `nutrition_rule_engine.build_structured_facts()`, hợp đồng hệ thống `get_llm_advisory_contract()` (cấm tuyệt đối tạo hoặc tính lại giá trị số mới), và top-3 đoạn tri thức truy xuất bằng cosine similarity (`models/gemini-embedding-001`, `SCORE_THRESHOLD = 0.45`) trên kho tài liệu RAG (`rag/knowledge_docs/` + CSDL NIN `class_names.py`).
- **Bộ kiểm chứng trích xuất số liệu tự động (Công thức 4.7):** trích xuất toàn bộ giá trị số kèm đơn vị (`kcal/calo`, `g/gram`, `mg`, `%`, `kg/m²` / `BMI`). Một giá trị số được coi là **có căn cứ (grounded)** nếu khớp trong dung sai $\pm 1\%$ với bất kỳ giá trị nào trong `facts JSON`, hằng số chuẩn RNI 2016 / WHO, đầu vào hồ sơ, hoặc đoạn RAG được truy xuất. Gán $e_j = 1$ nếu phản hồi $j$ chứa ít nhất một giá trị số không có căn cứ, và tính $HR = \frac{1}{n_r}\sum_{j=1}^{n_r} e_j$ kèm **khoảng tin cậy 95% Wilson** và kiểm định **McNemar chính xác (exact paired test)**.

---

### 2. Bảng 4.22 (Số Liệu Sẵn Sàng Điền Vào Báo Cáo Khóa Luận)

| Cấu hình thử nghiệm | Số kịch bản ($n_r$) | Số phản hồi có ảo giác ($\sum e_j$) | Tỷ lệ ảo giác $HR$ (%) | Khoảng tin cậy 95% (Wilson) | Tỷ lệ số liệu sai / tổng số liệu trích xuất | Độ trễ trung bình / P50 / P95 (s) | Các lỗi điển hình quan sát được |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **(A) Direct LLM** (Không Rule Engine, không RAG) | 30 | 30 | **100.00%** | `[88.65%, 100.00%]` | `180 / 389` (**46.27%**) | `2.24 / 2.08 / 2.53` | Sai BMR/TDEE & mục tiêu ngày (`55`), sai năng lượng bữa ăn (`49`), sai đa lượng P/F/C (`42`), sai tỷ lệ % TDEE/RNI (`19`), sai Natri (`14`), sai khối lượng (`1`) |
| **(B) Kiến trúc đề xuất** (Rule Engine JSON + Contract + RAG) | 30 | 0 | **0.00%** | `[0.00%, 11.35%]` | `0 / 408` (**0.00%**) | `2.48 / 2.26 / 4.25` | Không phát hiện giá trị số ngoài `facts JSON` / RNI (`0/408` giá trị số được trích dẫn) |

- **Kiểm định cặp McNemar chính xác (Paired Exact McNemar Test):** `30` cặp `(A=1, B=0)` và `0` cặp `(A=0, B=1)` $\Rightarrow$ **$p = 1.863 \times 10^{-9} \ll 0.001$** (sự khác biệt có ý nghĩa thống kê rất cao).
- **Bằng chứng chống "né tránh số liệu" (No-Abstention Proof):** Cấu hình (B) trích dẫn trung bình **`13.6` giá trị số/phản hồi** (`408` tổng cộng) — thậm chí **nhiều hơn** Cấu hình (A) (`389` tổng cộng, trung bình `13.0` số/phản hồi) — chứng minh rằng $HR = 0.00\%$ đạt được nhờ **trích dẫn chính xác tuyệt đối từ `facts JSON`**, không phải do né tránh nhắc tới số liệu.

---

### 3. Kiểm Tra Độ Nhạy Theo Ngưỡng Dung Sai & Nguồn Đối Chiếu

| Điều kiện kiểm chứng | Cấu hình (A) — $HR$ (%) | Cấu hình (A) — Lỗi theo số liệu | Cấu hình (B) — $HR$ (%) | Cấu hình (B) — Lỗi theo số liệu |
| :--- | :---: | :---: | :---: | :---: |
| Dung sai chuẩn **$\pm 1\%$** (Công thức 4.7) | `100.0%` (`30/30`) | `180 / 389` (`46.3%`) | **`0.0%` (`0/30`)** | **`0 / 408` (`0.0%`)** |
| Dung sai nới lỏng **$\pm 2\%$** | `100.0%` (`30/30`) | `120 / 389` (`30.8%`) | **`0.0%` (`0/30`)** | **`0 / 408` (`0.0%`)** |
| Dung sai nới lỏng **$\pm 5\%$** | `93.3%` (`28/30`) | `71 / 389` (`18.3%`) | **`0.0%` (`0/30`)** | **`0 / 408` (`0.0%`)** |
| Dung sai rất rộng **$\pm 10\%$** | `33.3%` (`10/30`) | `16 / 389` (`4.1%`) | **`0.0%` (`0/30`)** | **`0 / 408` (`0.0%`)** |
| Đối chiếu chặt **chỉ với `facts JSON` + RNI** (bỏ tập số RAG, $\pm 1\%$) | `100.0%` (`30/30`) | `180 / 389` (`46.3%`) | **`0.0%` (`0/30`)** | **`0 / 408` (`0.0%`)** |

---

### 4. Phân Tích Ví Dụ Điển Hình & Đóng Góp Kiến Trúc

1. **Ví dụ 1 (`P01_M2_ComSuon` — Nam 22t, 175 cm, 54 kg, tăng cân; Cơm tấm `267.6 g` + Canh `149.4 g`):**
   - **Ground-Truth Rule Engine:** `BMR = 1528.8 kcal`, `TDEE = 2102.1 kcal`, `Target = 2602.1 kcal`, bữa ăn `493.8 kcal` (`19.0%` mục tiêu), `Na = 364.7 mg`, `Carbs = 69.4 g`.
   - **Cấu hình (A) Direct LLM:** tự tính sai `BMR = 1450 kcal`, `TDEE = 1994 kcal`, `Target = 2494 kcal`; ước lượng sai bữa ăn thành `620 kcal` (lệch `+25.6%`), `Carbs = 90 g` (`+29.7%`), `Na = 650 mg` (`+78.2%`).
   - **Cấu hình (B) Hybrid:** trích dẫn chính xác `493.8 kcal`, `19.0%`, `22.4 g` protein, `15.2 g` fat, `69.4 g` carbs, tỷ lệ P:L:C `18% : 27% : 55%` và cảnh báo hệ thống.
2. **Ví dụ 2 (`P02_M1_BunBoHue` — Nữ 24t, 160 cm, 53 kg, giữ cân; Bún bò Huế `759.1 g` + Rau `83.5 g`):**
   - **Ground-Truth Rule Engine:** `TDEE = 1498.8 kcal`, bữa ăn `706.6 kcal` (`47.1%` TDEE), `Na = 1189.6 mg`.
   - **Cấu hình (A) Direct LLM:** tự tính sai `TDEE = 1650 kcal` (`+10.1%`), ước lượng protein `35–40 g` (thực tế `44.5 g`), tinh bột `80–90 g` (thực tế `71.1 g`), không lượng hóa được hàm lượng Natri cụ thể.
   - **Cấu hình (B) Hybrid:** trích dẫn chính xác `TDEE: 1498.8 kcal`, `706.6 kcal`, `47.1%`, `BMI 20.7`, `Natri 1189.6 mg` vượt ngưỡng cảnh báo `1000.0 mg` (`> 50%` giới hạn ngày).
3. **Chi phí độ trễ chấp nhận được:** Việc thêm `Structured Facts JSON` + `Contract Prompt` + top-3 ngữ cảnh RAG chỉ làm tăng độ trễ trung bình thêm `+0.24 s` (`2.24 s -> 2.48 s`, P50 `2.08 s -> 2.26 s`), hoàn toàn không ảnh hưởng đến trải nghiệm thời gian thực của người dùng.

---

### 5. Tệp Dữ Liệu & Kiểm Định Đầy Đủ

- Script thực nghiệm: [run_v3_rq7_hallucination_eval.py](file:///d:/Document/Year4_Semester1/KhoaLuanTotNghiep/FoodDetector-2%20-%20V3/scratch/run_v3_rq7_hallucination_eval.py)
- Kết quả JSON chi tiết: [v3_rq7_results.json](file:///d:/Document/Year4_Semester1/KhoaLuanTotNghiep/FoodDetector-2%20-%20V3/scratch/bench_cache_v2/v3_rq7_results.json)
- Nhật ký kiểm định toàn bộ 60 phản hồi (để rà soát thủ công): [v3_rq7_audit_60_responses.md](file:///d:/Document/Year4_Semester1/KhoaLuanTotNghiep/FoodDetector-2%20-%20V3/scratch/bench_cache_v2/v3_rq7_audit_60_responses.md)
