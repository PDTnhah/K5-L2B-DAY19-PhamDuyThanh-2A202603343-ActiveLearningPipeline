# Báo cáo Day 19 · Active learning

## 1. Dữ liệu

- **Weight khởi tạo:** `yolo26n.pt` (COCO pretrained). Mọi vòng dùng cùng cấu hình: 50 epoch, imgsz 640, batch 8, freeze 23 lớp, AdamW lr0 = 0,001, seed 19. Baseline là chính weight này, chưa train.
- **Bộ test:** 30 ảnh từ 3 đoạn ghi (R04, R05, R06, mỗi đoạn 10 ảnh). Tổng 92 box: `car` 78, `truck` 5, `pedestrian` 9. Có 3 ảnh 0 box (d19_068, d19_139, d19_267).
- **Cách chọn 20 ảnh vòng 0:** chọn rải đều theo đoạn ghi, 2–3 ảnh mỗi đoạn trong cả 7 đoạn của pool (R0'1 3, R02 3, R03 3, R07 3, R08 3, R09 3, R10 2).
- **Quy ước tự thêm khi gán nhãn:** N/A

## 2. Kết quả từng phase

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.670 | 0.776 | 0.826 | 0.800 | 0.883 | 0.305 | 0.823 |
| round0 | 20 | 0.726 | 0.753 | 0.793 | 0.772 | 0.864 | 0.589 | 0.726 |
| round1 | 35 | **0.881** | 0.856 | 0.902 | 0.878 | 0.921 | 0.858 | 0.862 |
| round2 | 50 | 0.845 | 0.810 | 0.880 | 0.844 | 0.905 | 0.791 | 0.838 |

## 3. Từng vòng active learning

| Vòng | Đã duyệt / được chọn | Box giữ / chỉnh / đổi lớp / thêm / xóa | ID bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 52 / 5 / 5 / 13 / 12 (pre-label 74 box → nhãn cuối 75) | d19_091 (0,96), d19_228 (0,96), d19_086 (0,95), d19_085 (0,94). Điểm 0,96 nghĩa là 3 box bất định nhất có confidence ~0,48–0,52. Đây là cảnh đông, 4–10 box conf ≥ 0,05 (trung bình 6,9 box/ảnh, pool 3,3). Ví dụ d19_091 ngược sáng, bóng râm đậm, xe đỗ dọc đường. Model round0 mới thấy 20 ảnh nên cũng đoán thừa `truck` (18 box `truck` gợi ý, còn 11 sau khi soát). |
| round2 | 15/15 | 38 / 0 / 0 / 3 / 4 (pre-label 42 box → nhãn cuối 41) | d19_124 (0,83), d19_271 (0,81), d19_207 (0,74), d19_117 (0,73). Ví dụ d19_124 có pickup có giá/thùng, ranh giới `car`/`truck`, và xe ở xa. Có 2 ảnh 0 box (d19_057, d19_061): model không đoán box nào nên nhận điểm mặc định 0,5 (tối đa 2 ảnh như vậy mỗi vòng). Tôi soát và giữ 0 box. |

## 4. Phân tích

- **So với baseline COCO (round2 − baseline):** mAP50 0,670 → 0,845 (+0,175). `truck` +0,486 (0,305 → 0,791), `car` +0,022, `pedestrian` +0,015. Baseline `truck` có precision 0,27 (4 TP, 11 FP): COCO đoán `truck` cho cả xe con. Round1 đưa FP `truck` xuống 4, round2 lên lại 6.
- **Lớp cải thiện nhiều nhất / kém nhất:** `truck` tăng nhiều nhất vì nhãn kiểu guideline (pickup → `car`) sửa đúng chỗ COCO nhầm, và tập train có 21 box `truck`. `pedestrian` gần như không đổi: recall 0,556 từ round1 (5/9), thấp hơn baseline (0,667), vì tổng cả train chỉ có 11 box `pedestrian` (2 + 5 + 4). `car` đã tốt từ baseline nên tăng ít.
- **Round2 kém round1 (−0,036 mAP50):** cả ba lớp đều giảm. Round2 chỉ thêm 41 box (có 1 `truck`, 4 `pedestrian`) và 2 ảnh 0 box, tức là ít thông tin mới. `truck` chỉ có 5 box test, đổi 2 FP là AP50 dao động rõ rệt. Đây là giả thuyết, chưa kiểm chứng bằng nhiều seed.
- **Lỗi theo ID ảnh (model round2):**
  - *Bỏ sót:* d19_266, hai `pedestrian` nhỏ (cao 43 và 30 px) đứng cạnh cốp xe mở, bị xe và hành lý che. Có thể do người nhỏ, bị che một phần, và train chỉ có 11 `pedestrian`. Cùng ảnh còn sót một `car` ở [236,148,262,177].
  - *Nhận nhầm:* d19_145, `car` conf 0,86 tại [162,153,185,169], không có nhãn test. Xem lại ảnh thì đây là một xe thật, cao đúng ~16 px, mà tôi bỏ sót khi gán test. d19_068 cũng thế (0,89). Vậy 2/12 FP `car` nhiều khả năng do thiếu nhãn test chứ không phải lỗi model (test đã chốt nên giữ nguyên). Ngoài ra d19_037 (pickup có giá nóc, nhãn `car`) bị đoán `truck` ở baseline, round0 và round2, chỉ đúng ở round1. Giả thuyết: ranh giới pickup/`truck` mong manh với ít ví dụ.
- **Ảnh model chọn khác ảnh tôi chọn ở vòng 0:** tôi chọn rải theo đoạn ghi nên có 4/20 ảnh 0 box và chỉ 2 box/ảnh. Model chọn ảnh có nhiều box mơ hồ: vòng 1 trung bình 5 box/ảnh (75 box/15 ảnh), không có ảnh 0 box, và có nhiều ảnh từ R07 (5/15). Điểm bất định các vòng sau thấp dần (cao nhất trong ảnh được chọn: 0,96 → 0,83 → 0,59). Ở vòng 3 chỉ còn 2 ảnh có điểm trên 0,5. Hai ảnh tiếp theo (d19_080, d19_110) là ảnh model không đoán box nào, được điểm mặc định 0,5. Vậy model còn ít ảnh thật sự phân vân, và 15 ảnh chọn thêm đem lại ít hơn vòng 1.

Ghi chú: các ví dụ lỗi lấy từ `test_predictions.csv` (conf ≥ 0,25, IoU ≥ 0,5), nhìn lại ảnh gốc để giả thuyết. `fn` và `fp` của từng lớp có trong `metrics.json` Round2, bỏ sót `truck`: N/A (FN = 0).

## 5. Giới hạn

- **Bộ test:** 30 ảnh chỉ từ 3 đoạn ghi, các ảnh cùng đoạn giống nhau nên số mẫu độc lập thấp hơn 30. Lớp `truck` có 5 box và `pedestrian` 9 box, nên AP50 theo lớp biến động mạnh, một box đổi là số đổi vài chục điểm phần trăm. Test do chính tôi gán nên ca sát ngưỡng 16 px (d19_145, d19_068) có thể làm lệch FP. Chỉ chạy một seed (19), nên chênh lệch nhỏ giữa round1 và round2 (0,036) chưa đủ để kết luận vòng 2 làm model xấu đi. Vì vậy tôi đọc kết quả theo xu hướng (baseline → round1 tăng rõ), không coi từng con số là chính xác.
- **Điểm dừng:** dừng sau vòng 2 vì đây là mức rubric yêu cầu (vòng 3 không cộng điểm), và round2 không cải thiện hơn round1. Nếu có thêm hai giờ: (1) duyệt 15 ảnh vòng 3 rồi train; (2) thêm ảnh có `pedestrian` và `truck` vì hai lớp này ít mẫu nhất; (3) chạy 3 seed để biết dao động; (4) rà lại các box ~16 px trong test và tìm nguồn lỗi nhầm `car`/`truck` ở pickup.
