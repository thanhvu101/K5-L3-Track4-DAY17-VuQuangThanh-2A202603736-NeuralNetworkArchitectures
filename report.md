# Báo cáo thực nghiệm Day 17 · Neural Network Architectures

- **Môi trường:** CPU (`torch 2.15.0+cpu`), 55.000 ảnh train MNIST, 5.000 ảnh validation, 10.000 ảnh test, 2 epoch cho mỗi cấu hình phân loại.
- **Model & config chọn:** `cnn`, config `w8-flatten-aug2` (`--model cnn --augment 2`).

---

## 1. So sánh MLP và CNN gốc (trung bình ± độ lệch chuẩn qua 3 seed: 0, 1, 2)

| Model | Config | Params | `val_acc` | `val_shift4` | `test_acc` | `train_s` | `p95_ms` (median) |
|---|---|---:|---:|---:|---:|---:|---:|
| `raw_mlp` | `default` | 50.890 | 0.9523 ± 0.0041 | 0.2796 ± 0.0101 | 0.9583 ± 0.0034 | 1.1 ± 0.0 | 0.019 |
| `cnn` | `w8-flatten` | 9.098 | 0.9811 ± 0.0015 | 0.6053 ± 0.0116 | 0.9846 ± 0.0011 | 12.6 ± 0.3 | 0.198 |

**Vai trò của việc dùng chung kernel (weight sharing):**
`cnn` (`w8-flatten`) chỉ dùng **9.098 tham số** — ít hơn **5,59 lần** so với `raw_mlp` (50.890 tham số) — nhưng đạt `val_acc` cao hơn **2,88 điểm phần trăm** (0.9811 so với 0.9523) và chịu dịch ảnh tốt hơn rõ rệt (`val_shift4` đạt 0.6053 so với 0.2796). Nguyên nhân là lớp tích chập dùng **cùng một bộ kernel 3×3** trượt qua mọi ô ảnh thay vì gán trọng số riêng cho từng toạ độ pixel như MLP. Nhờ vậy CNN tận dụng tính cục bộ (cạnh, nét cong) và tái sử dụng bộ dò đặc trưng trên toàn ảnh, giúp giảm mạnh số tham số, tránh học vẹt theo vị trí tuyệt đối và tổng quát hoá tốt hơn. Đổi lại, phép `unfold` + trượt cửa sổ khiến thời gian huấn luyện (12.6s so với 1.1s) và độ trễ dự đoán `p95_ms` (0.198 ms so với 0.019 ms) cao hơn MLP.

---

## 2. Kiểm tra xáo pixel (`--permute`) ở seed 0

| Model | Config | `val_acc` (ảnh gốc) | `val_acc` (`--permute`) | Chênh lệch | `test_acc` (gốc → xáo) |
|---|---|---:|---:|---:|---:|
| `raw_mlp` | `default` | 0.9482 | 0.9528 | +0.0046 | 0.9552 → 0.9586 |
| `cnn` | `w8-flatten` | 0.9822 | 0.9462 | −0.0360 | 0.9845 → 0.9496 |

**Ảnh hưởng của vị trí tương đối giữa các pixel:**
- Với `raw_mlp`, phép hoán vị cố định hầu như không làm giảm độ chính xác (thậm chí dao động nhẹ +0.46 điểm phần trăm trên tập val ở seed 0) vì tầng đầu kết nối đầy đủ từ toàn bộ 784 pixel nên hoàn toàn bất biến trước thứ tự sắp xếp pixel.
- Ngược lại, `cnn` giảm mạnh **−3,60 điểm phần trăm** trên validation (từ 0.9822 xuống 0.9462) và −3,49 điểm phần trăm trên test. Nguyên nhân là kernel 3×3 của CNN giả định các pixel nằm cạnh nhau trong không gian 2D có liên hệ ngữ nghĩa để ghép thành nét và hình khối; khi xáo trộn vị trí, vùng lân cận 3×3 trở thành 9 pixel rời rạc không còn cấu trúc cục bộ, làm mất lợi thế quy nạp không gian của CNN.

---

## 3. Thử nghiệm cải tiến và kiến trúc khác ở Bước 3 (seed 0)

Ngưỡng lọc theo rubric: giữ các cấu hình có `val_acc >= 0.9822 - 0.0050 = 0.9772` (so với CNN gốc seed 0), sau đó chọn cấu hình có `val_shift4` cao nhất.

| Model | Config | Params | `val_acc` | Đạt ngưỡng? | `val_shift4` | `p95_ms` | `train_s` |
|---|---|---:|---:|:---:|---:|---:|---:|
| `cnn` | `w8-flatten` (gốc) | 9.098 | 0.9822 | Mốc chuẩn | 0.6124 | 0.198 | 12.3 |
| `cnn` | `w8-flatten-aug2` | 9.098 | 0.9802 | Có (−0.0020) | **0.9096** | 0.257 | 13.7 |
| `cnn` | `w8-flatten-bn` | 9.146 | 0.9816 | Có (−0.0006) | 0.6354 | 0.279 | 14.7 |
| `cnn` | `w8-gap` | 1.418 | 0.6632 | Không | 0.6482 | 0.295 | 13.1 |
| `cnn_attn` | `default` (`CNN+attention`) | 15.306 | 0.9766 | Không (−0.0056) | 0.8822 | 0.734 | 18.0 |
| `lstm` | `default` (`recurrence`) | 24.714 | 0.9684 | Không (−0.0138) | 0.5008 | 0.204 | 5.1 |

**So sánh kiến trúc khác với CNN gốc và sự đánh đổi:**
- **`lstm`** (24.714 tham số — gấp 2,72 lần CNN gốc) đọc tuần tự 28 hàng pixel nên train nhanh hơn (5.1s so với 12.3s) và độ trễ gần tương đương (0.204 ms), nhưng `val_acc` thấp hơn (0.9684) và dễ tổn thương khi ảnh dịch ngang (`val_shift4 = 0.5008`) vì mỗi hàng bị dịch toạ độ đầu vào trực tiếp.
- **`cnn_attn`** (15.306 tham số) thêm một khối self-attention trên lưới đặc trưng 7×7 kèm `mean` pooling toàn cục nên chịu dịch rất tốt (`val_shift4 = 0.8822`), nhưng sát dưới ngưỡng `val_acc` (0.9766), train chậm hơn (18.0s) và độ trễ `p95_ms` tăng gấp **3,7 lần** (0.734 ms) do chi phí tính ma trận chú ý $49 \times 49$.
- **`cnn` (`w8-gap`)** dùng trung bình toàn cục nên bất biến dịch tốt (`val_shift4 = 0.6482` gần bằng `val_acc = 0.6632`), nhưng đánh mất thông tin vị trí tương đối giữa các nét (như phân biệt số 6 và 9) khi chỉ có 2 tầng conv cạn và 1.418 tham số.

---

## 4. Cấu hình đã chọn, kết quả qua 3 seed và rủi ro thực tế

**Lý do chọn:** Trong các cấu hình đạt ngưỡng `val_acc >= 0.9772` ở seed 0 (`w8-flatten-aug2` và `w8-flatten-bn`), **`cnn` với config `w8-flatten-aug2` (`--augment 2`)** có **`val_shift4 = 0.9096`** cao nhất (vượt xa `0.6354` của `w8-flatten-bn` và `0.6124` của CNN gốc), trong khi giữ nguyên số tham số (9.098) và chi phí suy luận.

**Đối chiếu kết quả qua 3 seed (0, 1, 2) — dùng số đo test cho báo cáo:**

| Model & Config | `val_acc` | `val_shift4` | `test_acc` | `shift2_acc` | `shift4_acc` | `train_s` | `p95_ms` (median) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn` `w8-flatten` (gốc) | 0.9811 ± 0.0015 | 0.6053 ± 0.0116 | 0.9846 ± 0.0011 | 0.9525 ± 0.0071 | 0.6300 ± 0.0125 | 12.6 ± 0.3 | 0.198 |
| **`cnn` `w8-flatten-aug2`** | **0.9793 ± 0.0009** | **0.9011 ± 0.0075** | **0.9851 ± 0.0005** | **0.9774 ± 0.0006** | **0.9109 ± 0.0062** | 13.9 ± 0.2 | 0.204 |

Qua 3 seed, `w8-flatten-aug2` giữ `test_acc` nhỉnh hơn nhẹ so với CNN gốc (**0.9851 ± 0.0005** so với **0.9846 ± 0.0011**) mà cải thiện độ chính xác khi dịch phải 2 pixel thêm **+2,49 điểm phần trăm** (`0.9774` vs `0.9525`) và dịch phải 4 pixel thêm **+28,09 điểm phần trăm** (`0.9109` vs `0.6300`).

**Rủi ro khi dùng thực tế:** Augmentation dịch tối đa ±2 pixel giúp đầu `flatten` làm quen với độ lệch vừa phải, nhưng **vẫn phụ thuộc vào phân bố vị trí đã gặp lúc train**: nếu ảnh thực tế bị dịch xa hơn (ví dụ 6–8 pixel), xoay nghiêng, phóng to/thu nhỏ, hoặc có nhiễu nền/đổi độ tương phản (không còn nền đen đồng nhất như MNIST chuẩn hoá), độ chính xác vẫn có thể tụt mạnh.

---

## 5. Bonus · Diffusion (Bước 4)

Huấn luyện `TinyUNet` (349.633 tham số) trong 3 epoch trên 55.000 ảnh MNIST mất **441.0s** trên CPU (`epoch 1: 0.1323 → epoch 2: 0.0421 → epoch 3: 0.0364`). Kết quả lấy mẫu 64 ảnh bằng DDIM (`eta=1`, `T=200`, `seed=0`):

| Số lần gọi mạng (`network_calls`) | Thời gian sinh 64 ảnh (`seconds_for_64`) | Thời gian mỗi lần gọi (`ms_per_call`) | Ảnh đầu ra | Nhận xét trực quan |
|---:|---:|---:|---|---|
| **200** | 12.02 s | 60.1 ms | `samples_200.png` | Nét chữ sắc nét, nền sạch, đa số chữ số nhận diện rõ ràng nhất. |
| **20** | 1.21 s | 60.3 ms | `samples_20.png` | Nhanh hơn **~10 lần**; chất lượng gần tương đương 200 bước, vẫn đọc được hầu hết chữ số dù một vài nét hơi mảnh hoặc méo nhẹ. |
| **5** | 0.35 s | 70.5 ms | `samples_5.png` | Nhanh hơn **~34 lần** nhưng bước nhảy quá lớn khiến nhiều chữ số bị nhòe, đứt nét và lẫn vệt nhiễu mờ quanh biên. |

Thời gian sinh ảnh tỉ lệ gần như tuyến tính với số lần gọi mạng (`12.02s → 1.21s → 0.35s`), thể hiện rõ đánh đổi giữa tốc độ suy luận và độ mịn của quá trình khử nhiễu lặp.
