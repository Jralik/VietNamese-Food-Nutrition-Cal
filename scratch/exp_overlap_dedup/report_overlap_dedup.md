# Kiểm chứng độc lập B — Khử chồng lấn mask cha–con trên 418 ảnh (Config C)

- **Tập dữ liệu:** 418 ảnh (`Dev/Val = 131`, `Hold-out Test = 287`), chỉ đọc trên cache đóng băng Config C.
- **Tần suất chồng lấn YOLO E2E:** `15/418` ảnh có cặp **khác lớp** `IoM >= 0.50`; `10/418` ảnh có cặp **cùng lớp** `IoM >= 0.50`; `23/418` ảnh bất kỳ `IoM >= 0.50`; `16/418` ảnh khác lớp `IoM >= 0.30`.
- **Tần suất chồng lấn Oracle GT:** `1/418` ảnh khác lớp `IoM >= 0.50` (`6/418` bất kỳ).

## 1. E2E Full-Meal Mass — Tập con ảnh có overlap KHÁC LỚP (IoM >= 0.50)

| Biến thể | Split | N | MAE (g) | RMSE (g) | MAPE (%) | Bias (g) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `C_base` | dev | 7 | 198.77 | 245.14 | 29.19 | -45.29 |
| `B1_diff_050` | dev | 7 | 169.49 | 213.14 | 22.84 | -134.89 |
| `B1_all_050` | dev | 7 | 169.49 | 213.14 | 22.84 | -134.89 |
| `B1_diff_030` | dev | 7 | 169.49 | 213.14 | 22.84 | -134.89 |
| `B2_drop_child_050` | dev | 7 | 174.11 | 220.72 | 23.43 | -174.11 |
| `B2_drop_parent_050` | dev | 7 | 153.69 | 206.61 | 19.67 | -150.26 |
| `C_base` | test | 5 | 145.2 | 166.12 | 76.8 | 145.2 |
| `B1_diff_050` | test | 5 | 78.58 | 86.98 | 37.2 | 5.78 |
| `B1_all_050` | test | 5 | 78.58 | 86.98 | 37.2 | 5.78 |
| `B1_diff_030` | test | 5 | 78.58 | 86.98 | 37.2 | 5.78 |
| `B2_drop_child_050` | test | 5 | 110.3 | 122.26 | 41.34 | -37.38 |
| `B2_drop_parent_050` | test | 5 | 127.96 | 160.84 | 37.12 | -58.28 |
| `C_base` | all | 12 | 176.45 | 215.76 | 49.03 | 34.08 |
| `B1_diff_050` | all | 12 | 131.61 | 172.2 | 28.82 | -76.28 |
| `B1_all_050` | all | 12 | 131.61 | 172.2 | 28.82 | -76.28 |
| `B1_diff_030` | all | 12 | 131.61 | 172.2 | 28.82 | -76.28 |
| `B2_drop_child_050` | all | 12 | 147.53 | 186.14 | 30.89 | -117.14 |
| `B2_drop_parent_050` | all | 12 | 142.97 | 188.89 | 26.94 | -111.93 |

## 2. E2E Full-Meal Mass — Tập con ảnh có overlap BẤT KỲ (IoM >= 0.50)

| Biến thể | Split | N | MAE (g) | RMSE (g) | MAPE (%) | Bias (g) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `C_base` | dev | 9 | 186.21 | 226.57 | 35.73 | -3.61 |
| `B1_diff_050` | dev | 9 | 163.43 | 199.82 | 30.79 | -73.3 |
| `B1_all_050` | dev | 9 | 134.64 | 188.08 | 18.92 | -106.22 |
| `B1_diff_030` | dev | 9 | 163.43 | 199.82 | 30.79 | -73.3 |
| `B2_drop_child_050` | dev | 9 | 167.03 | 206.12 | 31.25 | -103.81 |
| `B2_drop_parent_050` | dev | 9 | 151.14 | 194.41 | 28.33 | -85.26 |
| `C_base` | test | 9 | 111.98 | 139.16 | 82.17 | 101.73 |
| `B1_diff_050` | test | 9 | 74.97 | 90.77 | 60.17 | 24.28 |
| `B1_all_050` | test | 9 | 74.02 | 81.55 | 45.56 | -2.73 |
| `B1_diff_030` | test | 9 | 74.97 | 90.77 | 60.17 | 24.28 |
| `B2_drop_child_050` | test | 9 | 92.59 | 111.09 | 62.47 | 0.3 |
| `B2_drop_parent_050` | test | 9 | 102.4 | 135.68 | 60.12 | -11.31 |
| `C_base` | all | 18 | 149.09 | 188.01 | 58.95 | 49.06 |
| `B1_diff_050` | all | 18 | 119.2 | 155.19 | 45.48 | -24.51 |
| `B1_all_050` | all | 18 | 104.33 | 144.96 | 32.24 | -54.48 |
| `B1_diff_030` | all | 18 | 119.2 | 155.19 | 45.48 | -24.51 |
| `B2_drop_child_050` | all | 18 | 129.81 | 165.57 | 46.86 | -51.76 |
| `B2_drop_parent_050` | all | 18 | 126.77 | 167.64 | 44.23 | -48.28 |

## 3. E2E Full-Meal Mass — Toàn tập

| Biến thể | Split | N | MAE (g) | RMSE (g) | MAPE (%) | Bias (g) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `C_base` | dev | 130 | 98.42 | 129.25 | 35.17 | -43.64 |
| `B1_diff_050` | dev | 130 | 96.84 | 126.16 | 34.83 | -48.47 |
| `B1_all_050` | dev | 130 | 94.85 | 124.9 | 34.0 | -50.75 |
| `B1_diff_030` | dev | 130 | 96.84 | 126.16 | 34.83 | -48.47 |
| `B2_drop_child_050` | dev | 130 | 97.09 | 126.86 | 34.86 | -50.58 |
| `B2_drop_parent_050` | dev | 130 | 95.99 | 125.57 | 34.66 | -49.3 |
| `C_base` | test | 279 | 86.32 | 121.98 | 42.79 | -28.03 |
| `B1_diff_050` | test | 279 | 85.13 | 120.5 | 42.08 | -30.53 |
| `B1_all_050` | test | 279 | 85.1 | 120.29 | 41.61 | -31.4 |
| `B1_diff_030` | test | 279 | 85.14 | 120.5 | 42.08 | -30.54 |
| `B2_drop_child_050` | test | 279 | 85.7 | 121.05 | 42.15 | -31.3 |
| `B2_drop_parent_050` | test | 279 | 86.01 | 121.86 | 42.08 | -31.68 |
| `C_base` | all | 409 | 90.17 | 124.34 | 40.37 | -32.99 |
| `B1_diff_050` | all | 409 | 88.85 | 122.33 | 39.77 | -36.23 |
| `B1_all_050` | all | 409 | 88.2 | 121.78 | 39.19 | -37.55 |
| `B1_diff_030` | all | 409 | 88.86 | 122.33 | 39.77 | -36.24 |
| `B2_drop_child_050` | all | 409 | 89.32 | 122.93 | 39.84 | -37.43 |
| `B2_drop_parent_050` | all | 409 | 89.19 | 123.05 | 39.72 | -37.28 |

## 4. E2E Per-Group Mass — Toàn tập

| Biến thể | Split | N | MAE (g) | RMSE (g) | MAPE (%) | Bias (g) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `C_base` | dev | 146 | 77.21 | 100.81 | 32.52 | -32.84 |
| `B1_diff_050` | dev | 146 | 76.79 | 100.58 | 32.45 | -33.94 |
| `B1_all_050` | dev | 146 | 76.2 | 100.11 | 32.21 | -35.97 |
| `B1_diff_030` | dev | 146 | 76.79 | 100.58 | 32.45 | -33.94 |
| `B2_drop_child_050` | dev | 146 | 80.99 | 105.97 | 35.04 | -38.81 |
| `B2_drop_parent_050` | dev | 146 | 77.21 | 100.81 | 32.52 | -32.84 |
| `C_base` | test | 291 | 74.4 | 106.71 | 37.55 | -25.13 |
| `B1_diff_050` | test | 291 | 75.04 | 107.59 | 37.7 | -25.77 |
| `B1_all_050` | test | 291 | 75.58 | 108.28 | 37.86 | -26.3 |
| `B1_diff_030` | test | 291 | 75.03 | 107.59 | 37.7 | -25.77 |
| `B2_drop_child_050` | test | 291 | 76.15 | 109.22 | 38.3 | -27.03 |
| `B2_drop_parent_050` | test | 291 | 75.63 | 109.38 | 37.85 | -26.36 |
| `C_base` | all | 437 | 75.34 | 104.77 | 35.87 | -27.7 |
| `B1_diff_050` | all | 437 | 75.62 | 105.3 | 35.95 | -28.5 |
| `B1_all_050` | all | 437 | 75.79 | 105.62 | 35.97 | -29.53 |
| `B1_diff_030` | all | 437 | 75.62 | 105.3 | 35.94 | -28.5 |
| `B2_drop_child_050` | all | 437 | 77.76 | 108.15 | 37.21 | -30.97 |
| `B2_drop_parent_050` | all | 437 | 76.16 | 106.59 | 36.07 | -28.52 |

## 5. Oracle GT Full-Meal Mass — Toàn tập

| Biến thể | Split | N | MAE (g) | RMSE (g) | MAPE (%) | Bias (g) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `C_base` | dev | 130 | 78.65 | 112.0 | 24.42 | -34.99 |
| `B1_diff_050` | dev | 130 | 78.65 | 112.0 | 24.42 | -34.99 |
| `B1_all_050` | dev | 130 | 78.46 | 111.97 | 24.3 | -35.19 |
| `B1_diff_030` | dev | 130 | 78.65 | 112.0 | 24.42 | -34.99 |
| `B2_drop_child_050` | dev | 130 | 78.65 | 112.0 | 24.42 | -34.99 |
| `B2_drop_parent_050` | dev | 130 | 78.65 | 112.0 | 24.42 | -34.99 |
| `C_base` | test | 279 | 72.99 | 104.65 | 31.21 | -32.43 |
| `B1_diff_050` | test | 279 | 73.43 | 105.41 | 31.28 | -32.87 |
| `B1_all_050` | test | 279 | 72.95 | 104.98 | 31.15 | -32.38 |
| `B1_diff_030` | test | 279 | 73.43 | 105.41 | 31.28 | -32.87 |
| `B2_drop_child_050` | test | 279 | 73.98 | 107.04 | 31.36 | -33.41 |
| `B2_drop_parent_050` | test | 279 | 72.99 | 104.65 | 31.21 | -32.43 |
| `C_base` | all | 409 | 74.79 | 107.04 | 29.06 | -33.24 |
| `B1_diff_050` | all | 409 | 75.09 | 107.55 | 29.1 | -33.54 |
| `B1_all_050` | all | 409 | 74.7 | 107.25 | 28.97 | -33.28 |
| `B1_diff_030` | all | 409 | 75.09 | 107.55 | 29.1 | -33.54 |
| `B2_drop_child_050` | all | 409 | 75.46 | 108.64 | 29.15 | -33.91 |
| `B2_drop_parent_050` | all | 409 | 74.79 | 107.04 | 29.06 | -33.24 |

## 6. Chi tiết từng ảnh E2E có chồng lấn (IoM >= 0.30)

| Ảnh | Split | Cặp chồng lấn | GT bữa (g) | `C_base` | `B1_diff_050` | `B1_all_050` | `B2_drop_child_050` | `B2_drop_parent_050` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `BanhCuon2 (5).jpg` | test | Banh cuon in Banh cuon (IoM=0.66, same=True) | 315.7 | 272.2 | 272.2 | 248.0 | 272.2 | 272.2 |
| `BanhCuon2 (7).jpg` | test | Banh cuon in Com chien duong chau (IoM=1.00, same=False) | 315.7 | 390.4 | 233.5 | 233.5 | 268.4 | 122.0 |
| `BanhCuon2 (8).jpg` | test | Banh cuon in Banh cuon (IoM=0.73, same=True); Banh cuon in Banh cuon (IoM=1.00, same=True) | 315.7 | 375.9 | 375.9 | 220.0 | 375.9 | 375.9 |
| `BanhMiDucTri (1).jpg` | test | Banh mi in Banh mi (IoM=1.00, same=True) | 210.0 | 207.4 | 207.4 | 231.4 | 207.4 | 207.4 |
| `BoKho2(4).jpg` | test | Chanh in Rau (IoM=0.99, same=False) | 554.2 | 684.2 | 684.2 | 684.2 | 680.7 | 684.2 |
| `Bun Dau 1.jpg` | test | Bun dau in Bun dau (IoM=0.83, same=True) | — | 516.2 | 516.2 | 522.7 | 516.2 | 516.2 |
| `Bun Dau 2.jpg` | test | Bun dau in Bun dau (IoM=0.99, same=True) | — | 691.3 | 691.3 | 561.0 | 691.3 | 691.3 |
| `Bun Dau 3.jpg` | test | Bun in Bun dau (IoM=0.87, same=False); Bun dau in Bun dau (IoM=1.00, same=True); Bun dau in Bun dau (IoM=0.77, same=True) | — | 488.9 | 413.4 | 310.6 | 374.1 | 488.9 |
| `Bun Dau 4.jpg` | test | Bun in Bun dau (IoM=0.67, same=False); Bun dau in Bun dau (IoM=1.00, same=True) | — | 479.5 | 452.9 | 348.9 | 370.5 | 479.5 |
| `Bun Dau 6.jpg` | test | Bun in Bun dau (IoM=0.33, same=False); Dau hu in Bun dau (IoM=1.00, same=False) | — | 496.4 | 460.6 | 460.6 | 369.7 | 496.4 |
| `BunBoHue1 (2).jpg` | test | Chanh in Rau (IoM=0.44, same=False) | 894.5 | 866.1 | 866.1 | 866.1 | 866.1 | 866.1 |
| `BunMam(4).jpg` | dev | Heo quay in Bun mam (IoM=1.00, same=False) | 987.0 | 671.0 | 664.7 | 664.7 | 657.1 | 671.0 |
| `BunMam(6).jpg` | dev | Heo quay in Bun mam (IoM=1.00, same=False) | 987.0 | 581.7 | 577.4 | 577.4 | 570.8 | 581.7 |
| `HomeCook14 (2).jpg` | dev | Com in Com tam (IoM=0.99, same=False); Thit nuong in Com tam (IoM=1.00, same=False) | 465.4 | 797.0 | 403.3 | 403.3 | 393.7 | 403.3 |
| `HomeCook14 (7).jpg` | dev | Cha in Com tam (IoM=0.95, same=False) | 465.4 | 477.4 | 412.0 | 412.0 | 438.8 | 477.4 |
| `HomeCook14 (8).jpg` | dev | Cha in Xoi (IoM=0.96, same=False) | 465.4 | 406.2 | 331.7 | 331.7 | 358.0 | 406.2 |
| `HomeCook6 (6).jpg` | dev | Com in Xoi (IoM=0.98, same=False) | 529.1 | 722.7 | 650.2 | 650.2 | 341.1 | 381.6 |
| `IMG_20260927_134227.jpg` | test | Com in Com tam (IoM=1.00, same=False); Thit ga in Com tam (IoM=0.96, same=False) | 413.5 | 712.9 | 432.3 | 432.3 | 280.6 | 432.3 |
| `IMG_20260927_134244.jpg` | test | Com in Com tam (IoM=1.00, same=False) | 547.0 | 633.1 | 447.2 | 447.2 | 358.0 | 275.1 |
| `ThitGaChien (1).jpg` | test | Thit nuong in Thit nuong (IoM=1.00, same=True) | 54.6 | 230.1 | 230.1 | 143.1 | 230.1 | 230.1 |
| `ThitGaChien (3).jpg` | test | Thit nuong in Com tam (IoM=1.00, same=False) | 54.6 | 190.4 | 116.7 | 116.7 | 110.4 | 80.0 |
| `banh-mi4.jpg` | dev | Banh mi in Banh mi (IoM=0.97, same=True) | 242.6 | 363.9 | 363.9 | 249.4 | 363.9 | 363.9 |
| `banh-mi5.jpg` | dev | Banh mi in Banh mi (IoM=1.00, same=True) | 242.6 | 405.8 | 405.8 | 224.0 | 405.8 | 405.8 |
| `bun-rieu (3).jpg` | dev | Chanh in Rau (IoM=1.00, same=False) | 908.9 | 835.2 | 824.7 | 824.7 | 829.9 | 835.2 |
