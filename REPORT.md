# Báo cáo Day 18

Mã số: 2A202603066
Link fork GitHub: https://github.com/ductuong05it/K5-L2L3-Lab-Day18-LeDucTuong-2A202603066-DomainGap-Augmentation
Nơi train và thiết bị (CPU/GPU): Máy cá nhân (Windows) - GPU NVIDIA GeForce RTX 4060 Laptop GPU

## 1. Dữ liệu và rà nhãn

Mình đã rà lại toàn bộ hai tập ảnh thật từ nhãn gán sẵn của YOLO26x và chạy `python scripts/lab.py labels`. Kết quả thu được:
- Tập `test_real` (24 ảnh): 104 `car`, 28 `person` (giữ nguyên 132, chỉnh 0, thêm 0, xóa 11).
- Tập `real_train` (30 ảnh): 137 `car`, 11 `person` (giữ nguyên 147, chỉnh 1, thêm 0, xóa 29).

Lỗi nhiều nhất trong file prelabel là phần nắp capo ở mép dưới ảnh (của chính xe gắn camera) bị model nhận nhầm thành `car`, xuất hiện ở hầu hết tập `real_train` cũng như `r019.jpg` và `r030.jpg`. Ngoài ra có nhiều chỗ model gán người đi xe đạp hoặc xe máy vào nhãn (`r011.jpg`, `r015.jpg`, `r031.jpg`, `r033.jpg`), nhận nhầm biển hiệu trước tòa nhà ở `r031.jpg` hay bụi cây tối màu ở `r077.jpg` là xe, và vẽ 2 box chồng lên cùng một chiếc xe (`r028.jpg`, `r029.jpg`, `r032.jpg`).

Chỗ mình phải cân nhắc kỹ nhất là `r077.jpg` và `r021.jpg`. Ở `r077.jpg`, ngay phía trước chiếc Prius có một xe SUV màu tối bị che mất phần lớn thân, chỉ lộ một góc bên phải nhưng vẫn nhận ra dáng xe rõ ràng nên mình giữ lại box và kéo gọn vào đúng phần nhìn thấy. Còn bên phải `r021.jpg` có bóng người đứng trong vùng rất tối, nhìn không rõ đường nét nên mình quyết định không vẽ thêm box.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 65.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51.5 | 60.9 | 42.1 | 88.3 |
| synth_only | 34.2 | 46.0 | 22.4 | 99.2 |

Khi train hoàn toàn bằng ảnh CARLA (`synth_only`), model đạt 99.2 AP50 trên tập kiểm thử mô phỏng nhưng rớt xuống còn 34.2 AP50 trên tập ảnh thật (chênh lệch 65.0 điểm, riêng lớp `person` chỉ còn 22.4). Mở ảnh `results/synth_only_misses.jpg` có thể thấy model bỏ sót gần hết xe và người trong `r028.jpg` (kể cả chiếc bán tải trắng rất to sát mép phải), bỏ sót xe tải ở `r011.jpg` lẫn hai chiếc xe trắng đậu gần ở `r015.jpg`. Nguyên nhân dễ thấy là ảnh thật ngoài đời bị ngược sáng, loang bóng cây, có vùng phản chiếu kính lái và bị che mờ biển số/mặt người; trong khi ảnh simulator của CARLA có bề mặt trơn sạch, độ tương phản và hiệu ứng thời tiết đêm/mưa/sương khá đồng đều nên model học từ synth không khớp với ảnh thật.

## 3. Quá trình thử nghiệm

- **thu1** (`real: 1`, `synth: 200`, chưa bật augment): Mình thử trộn thêm 200 ảnh mô phỏng với giả thuyết là số mẫu `person` và góc nhìn đa dạng từ CARLA sẽ kéo điểm lên so với 30 ảnh thật ít ỏi. Kết quả AP50 thật tăng từ 51.5 lên 57.7 (`car` 66.4, `person` 49.0). Do có cải thiện rõ nên mình giữ hướng trộn synthetic và thử điều chỉnh lượng ảnh ở lượt sau.
- **thu2** (`real: 2`, `synth: 100` đã lọc `night: 0, rain: 0, fog: 0`): Ở lượt này mình đoán rằng bỏ hết ảnh đêm, mưa, sương và lặp ảnh thật 2 lần sẽ giảm được nhiễu từ simulator. Tuy nhiên AP50 thật lại hạ xuống 53.7 (riêng `person` tụt về 41.8). Lý do là tập `real_train` chỉ có 11 người, giảm synth xuống còn 100 ảnh làm mất đi phần lớn mẫu người đa dạng. Vì vậy ở lượt kế tiếp mình quay lại dùng 200 ảnh synth.
- **thu3** (giữ tỷ lệ `30+200` của `thu1`, bật augment đơn giản gồm `fliplr: 0.5`, `hsv`, `scale: 0.3`, `translate: 0.1`): Mình kỳ vọng các phép lật ngang, dịch, thu phóng và đổi màu nhẹ sẽ giúp model bớt phụ thuộc vào tông màu cố định của từng miền. Kết quả AP50 thật tăng lên 60.2 (`car` 67.3, `person` 53.2). Kiểm tra `results/thu3_batch.jpg` thấy ảnh không bị biến dạng gắt, box khớp vật thể nên mình giữ bộ augment này làm nền.
- **thu4** (`real: 2`, `synth: 200`, bật thêm `mosaic: 0.5`, `mixup: 0.15`, `offline` dùng `style: "fda"` cùng `paste_car: 2`, `paste_person: 2`, `iterations: 800`): Mình muốn thử chuyển phong cách ảnh thật sang synth bằng FDA và dán thêm vật thể nhỏ. Kết quả `car` lên được 70.2 nhưng `person` lại rớt còn 47.8 (AP50 chung còn 59.0). Khi mở `results/thu4_augmented.jpg`, mình thấy FDA lấy tông sáng ban ngày áp vào ảnh synth ban đêm khiến mặt đường xuất hiện nhiều mảng lóa trắng rất giả. Từ đó mình quyết định bỏ FDA và lọc bỏ ảnh đêm.
- **thu5** (`real: 3`, `synth: 180` lọc `night: 0`, `offline` với `copies: 1`, `apply_to: "real"`, `paste_car: 1`, `paste_person: 2`, giữ `mosaic: 0.3`, tăng `imgsz: 640`, `freeze: 0`, `iterations: 800`): Thay vì áp màu lên ảnh đêm, mình lọc bỏ hẳn ảnh đêm, dán thêm `person` và `car` cắt sẵn trực tiếp vào bản sao của ảnh thật để bù việc `real_train` thiếu người, đồng thời tăng `imgsz` lên 640 và mở khóa backbone để bắt vật thể ở xa tốt hơn. Kết quả AP50 thật đạt 65.7 (`car` 70.4, `person` 60.9). Xem `results/thu5_augmented.jpg` và `results/thu5_batch.jpg` thấy các vật thể dán hòa vào mặt đường và lề đường thật khá hợp lý, không bị lóa hay lệch box.
- **thu6** (từ `thu5`, tăng `real: 4`, `copies: 2`, `iterations: 1200`): Mình thử tăng thêm số bản sao ảnh thật và train lâu hơn xem có lên nữa không. Kết quả `car` tăng lên 73.5 và recall đạt 62.1, nhưng `person` giảm xuống 51.4 (AP50 chung còn 62.5), có lẽ do 11 mẫu người trong ảnh thật bị lặp đi lặp lại quá nhiều làm model hơi overfit. Vì vậy mình chốt chọn `thu5`.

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

Cấu hình cuối cùng mình chọn là `thu5` với 65.7 điểm AP50 trên ảnh thật, cao hơn baseline `real_only` (51.5) đúng +14.2 điểm AP50 (`car` tăng +9.5 và `person` tăng +18.8). Một hạn chế cần lưu ý là toàn bộ quá trình so sánh và chọn cấu hình đều chấm trên cùng một tập `test_real` chỉ có 24 ảnh (và 28 nhãn `person`), nên khi thử nhiều lượt liên tiếp rất dễ chọn trúng cấu hình hơi khớp may mắn vào đặc trưng của riêng 24 ảnh này; để khẳng định mức cải thiện ổn định ngoài thực tế thì cần đánh giá thêm trên một tập kiểm thử độc lập khác.
