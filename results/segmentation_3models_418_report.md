# Báo cáo Đối sánh 3 Mô hình Phân đoạn (MobileSAM, SAM 2.1, FoodSAM) trên Tập Mở rộng 418 Ảnh / 552 Thực thể / 55 Lớp

> [!NOTE]
> Thực nghiệm này thống nhất toàn bộ đánh giá **Mục 4.5 (RQ5 & Mục tiêu 5)** lên cùng tập dữ liệu kiểm thử mở rộng **`418` ảnh / `552` thực thể / `500` nhóm khối lượng / `409` bữa `Full-Meal` / `55` lớp món ăn Việt Nam**. Cả 3 mô hình đều được chạy trong **tiến trình cô lập (isolated process)** trên **`NVIDIA GeForce GTX 1650 (4 GB VRAM)`** để đo chính xác độ trễ và Peak VRAM không nhiễu chéo, đồng thời kết nối trực tiếp vào lõi tính thể tích/khối lượng **`A1–C6 + ArUco`** để đo tác động hạ nguồn.
>
> **Mã tái lập & dữ liệu gốc:**
> - Mã thực nghiệm: [run_3sam_benchmark_v2_418.py](file:///d:/Document/Year4_Semester1/KhoaLuanTotNghiep/FoodDetector-2%20-%20V3/scratch/run_3sam_benchmark_v2_418.py)
> - Dữ liệu JSON gốc: [segmentation_3models_418.json](file:///d:/Document/Year4_Semester1/KhoaLuanTotNghiep/FoodDetector-2%20-%20V3/scratch/bench_cache_v2/segmentation_3models_418.json)
> - Biểu đồ 300-DPI: [fig10_3sam_comparison_418_v2.png](file:///d:/Document/Year4_Semester1/KhoaLuanTotNghiep/FoodDetector-2%20-%20V3/results/thesis_figures_v2/fig10_3sam_comparison_418_v2.png)

---

## 1. Đánh giá thuần năng lực phân đoạn (`Oracle Box Benchmark`, `418` ảnh / `552` thực thể)

| Mô hình phân đoạn | Chế độ mặt nạ | Micro mIoU ↑ | Macro mIoU ↑ | Micro Dice ↑ | Boundary IoU ↑ | Thành công (`IoU ≥ 0,5`) ↑ | Hụt diện tích (`< 2/3` box) ↓ | Quá to (`> 95%` box) ↓ | Tràn ngoài box ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MobileSAM (`TinyViT`)** | Mặt nạ gốc (`Raw`) | **0,9522** | **0,9546** | **0,9745** | **0,5595** | 99,6% | 30,3% | 1,8% | 0,52% |
| MobileSAM (`TinyViT`) | Xử lý `Erode 3×3` | 0,9517 | 0,9540 | 0,9742 | 0,5487 | 99,6% | 31,9% | 1,8% | 0,48% |
| **MobileSAM (`Config C`)** | **Lọc ứng viên (`Cand Raw`)** | **0,9489** | **0,9501** | **0,9732** | **0,5199** | **100,0%** | **25,9%** | **0,0%** | **0,18%** |
| **SAM 2.1 (`Hiera-Small`)** | Mặt nạ gốc (`Raw`) | 0,9075 | 0,9031 | 0,9449 | 0,4783 | 97,5% | 49,5% | 0,2% | 0,28% |
| SAM 2.1 (`Hiera-Small`) | Xử lý `Erode 3×3` | 0,9006 | 0,8957 | 0,9406 | 0,4565 | 97,3% | 53,4% | 0,0% | 0,26% |
| SAM 2.1 (`Config C`) | Lọc ứng viên (`Cand Raw`) | 0,9015 | 0,9004 | 0,9418 | 0,4489 | 97,8% | 30,4% | 1,6% | 0,81% |
| **FoodSAM (`AMG + SETR`)** | **Mặt nạ gốc (`Raw`)** | 0,8824 | 0,8724 | 0,9292 | 0,3475 | 96,0% | 43,7% | 2,4% | 0,40% |
| FoodSAM (`AMG + SETR`) | Xử lý `Erode 3×3` | 0,8820 | 0,8716 | 0,9287 | 0,3526 | 96,2% | 45,8% | 2,2% | 0,39% |

- **Khẳng định vượt trội của MobileSAM trên quy mô 552 thực thể:** MobileSAM dẫn đầu tuyệt đối trên mọi chỉ số (`Micro mIoU = 0,9522` Raw / `0,9489` Config C; cao hơn SAM 2.1 `+4,47` đến `+4,74` điểm % và cao hơn FoodSAM `+6,65` đến `+6,98` điểm %), đạt **`100,0%` (`552/552`)** tỷ lệ phân đoạn thành công với `Config C` (0% tràn quá 95% hộp bao).
- **Khẳng định quyết định loại bỏ `Erode 3×3`:** Trên cả MobileSAM lẫn SAM 2.1, phép `Erode 3×3` đều làm **giảm** `mIoU` và `Boundary IoU` (MobileSAM BIoU: `0,5595 → 0,5487`; SAM 2.1 BIoU: `0,4783 → 0,4565`) đồng thời làm tăng tỷ lệ hụt diện tích.

---

## 2. Đánh giá phân đoạn theo 3 nhóm hình thái món ăn (`552` thực thể)

| Nhóm hình thái món ăn | Số mẫu (`n`) | MobileSAM Config C (`mIoU / BIoU`) | SAM 2.1 Config C (`mIoU / BIoU`) | FoodSAM Raw (`mIoU / BIoU`) |
| :--- | :---: | :---: | :---: | :---: |
| **Món nước trong tô (`soup_bowl`)** | 131 | **0,9472 / 0,4103** | 0,9066 / 0,3503 | 0,8369 / 0,2329 |
| **Món khô trên đĩa (`dry_plate`)** | 315 | **0,9514 / 0,5449** | 0,8992 / 0,4668 | 0,8933 / 0,3714 |
| **Món rời / nguyên liệu (`discrete_item`)** | 106 | **0,9434 / 0,5808** | 0,9020 / 0,5175 | 0,9065 / 0,4184 |

---

## 3. Hiệu năng thời gian suy luận và tài nguyên phần cứng (`418` ảnh, `GTX 1650 — 4 GB`)

| Chỉ tiêu đo lường (`N = 418` ảnh, tiến trình cô lập) | **MobileSAM (`TinyViT`)** | SAM 2.1 (`Hiera-Small`) | FoodSAM (`AMG + SETR-MLA`) |
| :--- | :---: | :---: | :---: |
| Tiền xử lý (`Preprocess`) | 26,8 ms | **2,2 ms** | 0,0 ms |
| Mã hóa ảnh (`Encode`) | **118,4 ms** | 349,9 ms | 4.453,5 ms |
| Giải mã prompt / ghép ngữ nghĩa (`Decode`) | 37,4 ms | **27,0 ms** | 2.619,9 ms |
| Hậu xử lý (`Postprocess`) | 143,2 ms | 29,4 ms | 18,3 ms |
| **Tổng thời gian (Mean ± Std)** | **325,8 ± 422,1 ms** | 408,5 ± 132,8 ms | 7.091,7 ± 2.113,4 ms |
| **Thời gian trung vị (`Median P50`)** | **182,2 ms** | 368,7 ms | 6.238,1 ms |
| Phân vị 95% (`P95 Latency`) | 1.028,3 ms | **686,7 ms** | 11.636,4 ms |
| **Peak GPU VRAM** | **313,2 MiB** | 623,4 MiB | 1.594,7 MiB |
| Mean CPU RAM | **3.302,2 MiB** | 4.200,2 MiB | 4.836,6 MiB |
| Số ca tràn bộ nhớ (`OOM`) | **0 / 418 (0%)** | **0 / 418 (0%)** | **0 / 418 (0%)** |

- **MobileSAM nhanh hơn `21,8×` so với FoodSAM** (và nhanh hơn `2,0×` theo trung vị `P50` so với SAM 2.1), đồng thời chỉ tốn **`313,2 MiB` VRAM** (bằng `1/2` SAM 2.1 và `1/5` FoodSAM).

---

## 4. Đánh giá liên chuỗi YOLO Box Prompt (`552` GT) & Tác động lên Sai số Khối lượng Hạ nguồn (`500` nhóm / `409` bữa `Full-Meal`)

| Mô hình phân đoạn | YOLO `TH1` mIoU (`n=368`) | YOLO `TH2` mIoU (`n=104`) | Thành công toàn chuỗi (`IoU≥0,5`) | **Khối lượng 500 nhóm (`MAE / MAPE / r`)** | **Trọn bữa `409` Full-Meal (`MAE / MAPE`)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *GT Polygon (Trần tham chiếu)* | — | — | — | *64,86 g / 30,86% / r=0,927* | *74,80 g / 28,94%* |
| **MobileSAM (`Config C`)** | **0,9385** | **0,9150** | **66,7% (`368/552`)** | **64,61 g / 30,71% / r=0,930** | **74,79 g / 29,06%** |
| SAM 2.1 (`Config C`) | 0,8922 | 0,8753 | 65,6% (`362/552`) | 72,16 g / 32,80% / r=0,914 | 83,69 g / 31,42% |
| FoodSAM (`Raw`) | 0,8734 | 0,8546 | 63,4% (`350/552`) | 87,08 g / 36,03% / r=0,879 | 100,81 g / 34,13% |

![So sánh 3 mô hình phân đoạn trên 418 ảnh và tác động khối lượng hạ nguồn](file:///d:/Document/Year4_Semester1/KhoaLuanTotNghiep/FoodDetector-2%20-%20V3/results/thesis_figures_v2/fig10_3sam_comparison_418_v2.png)

> [!IMPORTANT]
> **Kết luận chốt cho Mục tiêu (5) & RQ5:** MobileSAM (`Config C`) là phương án tối ưu toàn diện trên cả 3 trục — **chất lượng mặt nạ cao nhất (`0,9489` mIoU, `100%` thành công)**, **nhẹ và nhanh nhất (`182,2 ms` P50, `313,2 MiB` VRAM)**, và **giữ sai số khối lượng hạ nguồn sát tuyệt đối với mặt nạ thủ công GT Polygon (`30,71%` vs `30,86%`)**, vượt trội rõ rệt so với SAM 2.1 (`32,80%`, `+7,55 g` MAE) và FoodSAM (`36,03%`, `+22,47 g` MAE).
