# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (giữ cố định cho toàn bộ `baseline`, `round0`, `round1` và `round2` với cùng cấu hình `epochs=50`, `imgsz=640`, `freeze=23`).
- **Số ảnh test và số box theo từng lớp:** 30 ảnh cố định (10 ảnh/đoạn từ `R04`, `R05`, `R06`), tổng cộng 103 box gồm `car`: **82**, `truck`: **11**, `pedestrian`: **10**.
- **Cách tôi chọn 20 ảnh vòng 0 và lý do:** Dùng `python tools/al.py init --seed 42` để lấy ngẫu nhiên có kiểm soát 20 ảnh trải đều trên cả 7 đoạn ghi của `pool` (`R01`, `R02`, `R03`, `R07`, `R08`, `R09` mỗi đoạn 3 ảnh; `R10` 2 ảnh), đảm bảo hai ảnh cùng đoạn ghi cách nhau ít nhất 3 giây. Cách chọn này giúp tập train ban đầu đa dạng bối cảnh đường phố, ánh sáng và góc nhìn, tránh trùng lặp khung hình liên tiếp.
- **Quy ước tôi tự thêm khi gán nhãn:**
  - Với xe bán tải pickup thùng thấp chuẩn có lắp thêm khung giá nóc/giá chở đồ và kéo rơ-moóc (ví dụ `d19_037.jpg`): gán **`car`** cho xe kéo, bỏ hẳn rơ-moóc và ôm gọn khung giá nóc gắn cố định trên xe.
  - Với xe bán tải đã thay bằng thùng chuyên dụng có ngăn tủ/hộp dụng cụ (utility/service body) kèm giá thang trên nóc: gán **`truck`** và ôm cả giá thang gắn trên nóc để nhất quán giữa các khung hình.
  - Với các xe ở xa sát ngưỡng chiều cao 16 px: chỉ giữ khi nhìn rõ hình khối xe và cao từ 16 px trở lên; các chấm mờ không nhận diện được lớp thì bỏ nhất quán ở cả bộ test và các vòng train.

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.658 | 0.827 | 0.786 | 0.806 | 0.901 | 0.333 | 0.741 |
| round0 | 20 | 0.704 | 0.832 | 0.816 | 0.824 | 0.934 | 0.426 | 0.752 |
| round1 | 35 | 0.778 | 0.854 | 0.854 | 0.854 | 0.937 | 0.607 | 0.791 |
| round2 | 50 | 0.754 | 0.830 | 0.854 | 0.842 | 0.937 | 0.537 | 0.789 |

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test.

## 3. Từng vòng active learning

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15 / 15 | 25 / 33 / 3 / 14 / 12 | `d19_086.jpg` (uncertainty = `0.9668`): cảnh hoàng hôn ngược sáng gắt, bên trái có xe tải thùng trắng đỗ xen lẫn dãy xe con chồng nhau, còn bên phải có người đi bộ đứng sát cột đèn trong bóng râm tối nên model phân vân cả vị trí box lẫn phân biệt lớp (`truck`/`car`/`pedestrian`). |
| round2 | 15 / 15 | 24 / 18 / 1 / 10 / 10 | `d19_237.jpg` (uncertainty = `0.7733`): ngã tư ngược sáng chiều tà, bên phải có xe pickup đỗ sát bụi cây bị che một phần và phía xa có nhiều xe nhỏ sát ngưỡng 16 px lẫn thiết bị công trình, khiến model xuất nhiều box có độ tin cậy lưng chừng quanh 0,5. |

## 4. Phân tích

- **So sánh model sau train với baseline COCO:**
  - Tổng thể **mAP50** tăng mạnh từ `0.658` (`baseline`) lên `0.704` (`round0`, +0,046), đạt đỉnh `0.778` ở `round1` (+0,120) và đạt `0.754` ở `round2` (+0,096 so với `baseline`). Recall tổng tăng từ `0.786` lên `0.854` và giữ ổn định ở cả `round1` và `round2`; F1 tăng từ `0.806` lên `0.854` (`round1`) và `0.842` (`round2`).
  - Theo từng lớp (so `round2` với `baseline`): `car` tăng từ `0.901` lên `0.937` (+0,036; Recall tăng từ `0.841` lên `0.927`), `truck` tăng từ `0.333` lên `0.537` (+0,204, từng đạt `0.607` ở `round1`), `pedestrian` tăng từ `0.741` lên `0.789` (+0,048).
  - Pre-label cũng cải thiện rõ giữa hai vòng: số box phải chỉnh giảm từ 33 xuống 18 và số box đổi lớp giảm từ 3 xuống 1 dù số box giữ nguyên gần như tương đương (25 và 24).
- **Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao?**
  - **Cải thiện nhiều nhất:** `truck` (+0,204 từ `0.333` lên `0.537`, thậm chí +0,274 ở `round1`). Lý do là `baseline` COCO có độ chính xác trên `truck` rất thấp (`Precision = 0.400`, `FP = 9`) do khác biệt định nghĩa giữa COCO (thường gán cả pickup, xe buýt hoặc rơ-moóc vào `truck`) với guideline của bài lab. Khi được fine-tune theo đúng nhãn của lab (đặc biệt vòng 1 bổ sung tới 12 box `truck`), model học phân tách `truck` và `car` tốt hơn hẳn.
  - **Kém nhất:** `truck` vẫn là lớp có AP50 thấp nhất (`0.537` ở `round2`, `Precision = 0.500`, `Recall = 0.545`), và cũng là nguyên nhân chính khiến mAP50 của `round2` giảm nhẹ so với `round1` (`0.778` → `0.754`, số `FP` của `truck` tăng từ 3 lên 6). Nguyên nhân là tổng mẫu `truck` còn ít (chỉ 23 box trong 50 ảnh train, trong đó vòng 2 chỉ thêm 5 box), ngoại hình đa dạng dễ nhầm với pickup/van (`car`), và trên bộ test chỉ có 11 box `truck` nên chỉ cần lệch thêm vài dự đoán là AP50 dao động mạnh.
- **Lỗi theo ID ảnh (trên `results/round2/test_predictions.csv` và `preview.jpg`):**
  - **Ví dụ bỏ sót (FN):** `d19_042.jpg` — bỏ sót người đi bộ (`pedestrian`) đứng cạnh gốc cây và biển STOP trong bóng râm đậm bên phải lề đường, tọa độ nhãn test `(369.0, 132.0, 380.0, 165.0)` (cao 33 px, rộng 11 px), không có dự đoán `pedestrian` nào ở ngưỡng `conf >= 0.25`. *Giả thuyết:* Người mặc đồ tối màu đứng trong vùng bóng râm dày nên tương phản với nền cây rất thấp, chiều ngang hẹp (11 px), trong khi toàn bộ 50 ảnh train mới chỉ có 14 box `pedestrian`.
  - **Ví dụ nhận nhầm (FP):** `d19_037.jpg` — chiếc xe bán tải Ford màu trắng có khung giá nóc đen (nhãn test là `car` tại `(156.0, 119.0, 404.0, 213.0)`) bị model dự đoán nhầm thành `truck` tại `(162.6, 122.7, 402.9, 211.9)` với `conf = 0.563` (IoU = `0.92` so với nhãn `car`). *Giả thuyết:* Trọng số gốc COCO vốn có xu hướng gán xe bán tải cỡ lớn và xe có khung giá chở đồ vào lớp `truck`; với 50 ảnh train và chỉ mở khóa đầu phát hiện (`freeze=23`), số ví dụ pickup mang giá nóc được gán `car` chưa đủ nhiều để xóa hoàn toàn thiên lệch cũ của COCO.
- **Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0?**
  - Ở vòng 0, 20 ảnh được rải đều qua cả 7 đoạn ghi (`R01`–`R10`, mỗi đoạn 2–3 ảnh), gồm nhiều cảnh thông thoáng, ít đối tượng (trung bình `2,55` box/ảnh: 51 box trên 20 ảnh).
  - Ở vòng 1 và vòng 2, chiến lược chọn theo độ bất định tập trung mạnh vào các đoạn đông xe và khó hơn (vòng 1 tập trung vào `R07`, `R08`, `R01`, `R03` với mật độ `5,00` box/ảnh: 75 box trên 15 ảnh; vòng 2 có `3,53` box/ảnh: 53 box trên 15 ảnh), thường là cảnh ngược sáng hoàng hôn, dãy xe đỗ chồng lớp, xe ở xa gần ngưỡng 16 px hoặc các ca biên giữa `car` và `truck` (pickup, van, xe tải).

## 5. Giới hạn

- **Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách diễn giải kết quả như thế nào?**
  - Cỡ mẫu rất nhỏ, đặc biệt ở hai lớp thiểu số (`truck` chỉ có 11 box, `pedestrian` chỉ có 10 box). Chỉ cần model đoán đúng/sai thêm 1–2 vật là AP50 của lớp đó biến động 5–10 điểm phần trăm, dẫn tới dao động mAP50 giữa `round1` (`0.778`) và `round2` (`0.754`) mang nhiều nhiễu thống kê hơn là dấu hiệu model thực sự kém đi.
  - Cả 30 ảnh chỉ đến từ 3 đoạn ghi (`R04`, `R05`, `R06`) nên chưa phản ánh đầy đủ điều kiện thời tiết, ban đêm, mật độ giao thông hoặc góc camera khác; do đó kết quả chỉ nên dùng để so sánh xu hướng tương đối giữa các vòng chứ không thể suy rộng thành hiệu năng ngoài thực tế.
- **Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ?**
  - Tôi dừng ở **vòng 2** (50 ảnh train) vì đã hoàn thành đủ hai vòng active learning theo yêu cầu, mAP50 tăng rõ rệt so với baseline (`0.658` → `0.754`), điểm bất định đỉnh đã giảm đáng kể (`0.967` ở vòng 1 xuống `0.773` ở vòng 2) và độ chính xác của lớp chính `car` đã bão hòa quanh `0.937`.
  - Nếu có thêm hai giờ, tôi sẽ: (1) thực hiện tiếp **vòng 3** từ `selections/round3.txt` để bổ sung thêm mẫu khó, nhất là các ca biên pickup/van (`car` vs `truck`) và `pedestrian` trong bóng râm; (2) rà soát phân bố lớp và các ca lỗi lặp lại trên tập train (không đụng vào bộ test) để hiểu nguyên nhân `FP` lớp `truck` tăng ở vòng 2; (3) thiết lập một tập validation tách riêng từ `pool` (tách theo đoạn ghi) để thử nghiệm có kiểm soát `yolo26s.pt` hoặc mở khóa thêm một vài tầng backbone thay vì cố định `freeze=23`.
