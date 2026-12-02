# Báo cáo Day 18

Mã số: 2A202603066
Link fork GitHub: https://github.com/ductuong05it/K5-L2L3-Lab-Day18-LeDucTuong-2A202603066-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Local (Windows) — GPU NVIDIA GeForce RTX 4060 Laptop GPU

## 1. Dữ liệu và rà nhãn

Sau khi rà từng ảnh trên hai tập dữ liệu thật và chạy lệnh `labels`, kết quả thống kê như sau:
- Tập `test_real` (24 ảnh): 104 `car`, 28 `person` (giữ nguyên 132, chỉnh 0, thêm 0, xóa 11).
- Tập `real_train` (30 ảnh): 137 `car`, 11 `person` (giữ nguyên 147, chỉnh 1, thêm 0, xóa 29).

Các lỗi phổ biến của nhãn gán sẵn từ YOLO26x gồm: gán nhầm phần nắp capo của chính xe gắn camera thành `car` (xuất hiện dày đặc trong `real_train` và ở ảnh `r019.jpg`, `r030.jpg`), gán người đang đi xe đạp hoặc xe máy thành `person`/`car` (như `r011.jpg`, `r015.jpg`, `r031.jpg`, `r033.jpg`), gán nhầm biển hiệu tòa nhà (`r031.jpg`) hoặc bụi cây tối màu (`r077.jpg`) thành `car`, và tạo box trùng lồng lên cùng một xe (`r028.jpg`, `r029.jpg`, `r032.jpg`). Một trường hợp khó quyết định là chiếc xe SUV màu tối bị che khuất một phần phía sau xe Prius trong `r077.jpg`: phần nhìn thấy vẫn đủ lớn và rõ nên giữ lại nhưng thu gọn khung sát phần lộ ra, còn người đứng lẫn trong bóng tối bên phải `r021.jpg` quá mờ nên không thêm box.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 65.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.5 | 60.9 | 42.1 | 88.3 |
| synth_only | 34.2 | 46.0 | 22.4 | 99.2 |

Mô hình `synth_only` đạt tới 99.2 AP50 trên ảnh mô phỏng nhưng chỉ đạt 34.2 AP50 trên ảnh thật (chênh lệch 65.0 điểm, trong đó lớp `person` tụt xuống chỉ còn 22.4). Quan sát `results/synth_only_misses.jpg` cho thấy mô hình bỏ sót hàng loạt xe ô tô và người đi bộ trong `r028.jpg` (kể cả xe bán tải trắng lớn ở góc phải), xe tải và người đi bộ trong `r011.jpg`, cũng như các xe đậu sát nhau ở `r015.jpg`. Nguyên nhân chính của domain gap là ảnh thật có ánh sáng ngược nắng, bóng cây loang lổ, vùng tối thiếu sáng, phản chiếu kính lái và vùng làm mờ biển số/khuôn mặt, trong khi ảnh mô phỏng CARLA có bề mặt trơn láng, ánh sáng đồng đều hoặc hiệu ứng đêm/mưa/sương nhân tạo khác biệt hẳn về phân bố màu và kết cấu.

## 3. Quá trình thử nghiệm

- **thu1** (`real: 1`, `synth.count: 200`, không augment): Giả thuyết là bổ sung 200 ảnh mô phỏng sẽ tăng đa dạng góc nhìn và mẫu `person` cho tập train thật ít ỏi. Kết quả AP50 thật tăng từ 51.5 lên 57.7 (`car` 66.4, `person` 49.0). Quyết định giữ hướng trộn synthetic và thử giảm số lượng kết hợp lọc điều kiện.
- **thu2** (`real: 2`, `synth.count: 100`, lọc `night: 0, rain: 0, fog: 0`): Giả thuyết là loại bỏ ảnh đêm/mưa/sương và lặp ảnh thật 2 lần sẽ giảm nhiễu domain. Kết quả AP50 thật chỉ đạt 53.7 (`person` giảm còn 41.8), vì cắt giảm xuống 100 ảnh synth làm mất nhiều mẫu `person` đa dạng trong khi `real_train` chỉ có 11 người. Quyết định quay lại mức 200 ảnh synth và thử augmentation.
- **thu3** (giữ cấu hình `thu1`, bật augmentation đơn giản `fliplr: 0.5`, `hsv`, `scale: 0.3`, `translate: 0.1`): Giả thuyết là biến đổi hình học và màu sắc nhẹ giúp model tổng quát hóa tốt hơn giữa hai miền. Kết quả AP50 thật tăng lên 60.2 (`car` 67.3, `person` 53.2). Soát `results/thu3_batch.jpg` thấy ảnh và box giữ nguyên hình dạng tự nhiên, không bị méo. Quyết định giữ bộ augmentation đơn giản này làm nền để thử nâng cao.
- **thu4** (`real: 2`, `synth.count: 200`, bật `mosaic: 0.5`, `mixup: 0.15`, `offline` FDA + `paste_car: 2`, `paste_person: 2`, 800 bước): Giả thuyết là đổi phong cách FDA và dán vật thể sẽ kéo ảnh synth lại gần ảnh thật. Kết quả `car` tăng lên 70.2 nhưng `person` giảm còn 47.8 (tổng 59.0). Soát `results/thu4_augmented.jpg` phát hiện FDA áp ánh sáng ban ngày lên ảnh synth ban đêm gây ra các vệt lóa trắng gắt trên mặt đường. Quyết định bỏ FDA và lọc bỏ ảnh đêm.
- **thu5** (`real: 3`, `synth.count: 180` lọc `night: 0`, `offline` dán `paste_car: 1`, `paste_person: 2` lên ảnh thật với `copies: 1`, `mosaic: 0.3`, `imgsz: 640`, `freeze: 0`, 800 bước): Giả thuyết là bỏ ảnh đêm, dán thêm người/xe cắt sẵn trực tiếp vào ảnh thật để tăng số mẫu `person` trên nền đường thật, đồng thời tăng `imgsz` lên 640 và mở khóa backbone sẽ giúp bắt vật thể nhỏ tốt hơn. Kết quả AP50 thật nhảy vọt lên **65.7** (`car` 70.4, `person` 60.9). Soát `results/thu5_augmented.jpg` thấy vật thể dán hòa vào nền đường thật khá tự nhiên.
- **thu6** (từ `thu5`, tăng `real: 4`, `copies: 2`, `iterations: 1200`): Giả thuyết là tăng thêm bản sao ảnh thật và số bước train sẽ giúp hội tụ tốt hơn. Kết quả `car` đạt 73.5 và recall đạt 62.1, nhưng `person` giảm về 51.4 (tổng 62.5) do lặp 11 mẫu `person` thật quá nhiều lần gây thiên lệch. Quyết định chọn `thu5`.

## 4. Kết quả và kết luận

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.5 | 60.9 | 42.1 | 53.0 | 74.5 | 88.3 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 34.2 | 46.0 | 22.4 | 29.5 | 81.2 | 99.2 |
| thu5 | 90+180+30 | 800 | 640 | 0 | 65.7 | 70.4 | 60.9 | 55.3 | 73.7 | 99.4 |
| thu6 | 120+180+60 | 1200 | 640 | 0 | 62.5 | 73.5 | 51.4 | 62.1 | 79.6 | 97.8 |
| thu3 | 30+200+0 | 400 | 480 | 10 | 60.2 | 67.3 | 53.2 | 52.3 | 72.6 | 99.8 |
| thu4 | 60+200+200 | 800 | 480 | 10 | 59.0 | 70.2 | 47.8 | 56.1 | 74.7 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 57.7 | 66.4 | 49.0 | 53.8 | 83.5 | 99.8 |
| thu2 | 60+100+0 | 400 | 480 | 10 | 53.7 | 65.6 | 41.8 | 52.3 | 77.5 | 100.0 |

Cấu hình được chọn là **`thu5`**, đạt **65.7** điểm AP50 trên tập ảnh thật, cải thiện **+14.2 điểm AP50** so với baseline `real_only` (51.5 điểm), trong đó lớp `car` tăng +9.5 điểm và lớp `person` tăng +18.8 điểm. Tuy nhiên, do chỉ có 24 ảnh trong `test_real` được dùng lặp lại để đánh giá và lựa chọn qua nhiều lượt thử nghiệm (với 28 nhãn `person`), việc chọn cấu hình theo điểm số cao nhất trên cùng một tập nhỏ tiềm ẩn nguy cơ overfitting nhẹ vào đặc trưng riêng của 24 ảnh này; hiệu quả tổng quát thực sự cần được kiểm chứng thêm trên tập kiểm thử độc lập khác.
