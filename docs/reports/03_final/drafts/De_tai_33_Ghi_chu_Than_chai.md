# Tổng hợp Toàn bộ Nội dung Kỹ thuật & Thực nghiệm: Luồng Quay Ngang Thân Chai (Phân hệ Thân chai)

> **Nguồn trích xuất:** [33_BC_cap_nhat_ROI_KFold_v3.docx](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/bao-cao/33_BC_cap_nhat_ROI_KFold_v3.docx)  
> **Mục đích:** Tập hợp đầy đủ mọi thông số trắc địa, dữ liệu, thuật toán tiền xử lý, mô hình, quy tắc hiệu chuẩn, kết quả định lượng (Single-Split, 5-Fold CV, OOF, theo nhóm dị vật, độ trễ), phân tích khung hình đặc trưng, hạn chế và định hướng để làm tư liệu viết bản báo cáo mới.

---

## 1. Bối cảnh, Vai trò Quang học & Bố trí Trắc địa Camera

- **Vai trò trong kiến trúc đa góc nhìn ($f(X_k) = f_{\text{side}}(I_{\text{side}}) \lor f_{\text{bottom}}(I_{\text{bottom}}) \lor f_{\text{meniscus}}(I_{\text{meniscus}})$):**
  - **Đặc điểm đối tượng kiểm định (theo [thong_so_bo_tri_camera.md](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/technical/thong_so_bo_tri_camera.md)):** Chai **chất lỏng trong suốt màu đỏ** dung tích **330 ml** (không ghi tên thương hiệu), chiều cao chai **22 cm**, độ cao mực chất lỏng tính từ đáy **16 cm**, đường kính thân lớn nhất **5 cm**; thân gần hình trụ (có các đường cong và gân định hình, có thể xấp xỉ hình trụ đường kính 5 cm trong tính toán sơ bộ), đặt đứng thẳng trên băng chuyền chuyển động theo chiều âm `−Ox` (phải sang trái).
  - Luồng quay ngang thân chai chuyên trách giám sát cột chất lỏng bên trong thân chai đang chuyển động liên tục trên băng chuyền, nơi các dị vật lơ lửng, xoay theo dòng xoáy 3 chiều hoặc bám vào thành chai.
- **Thông số trắc địa & thiết bị chính xác của Luồng quay ngang (Camera 3 – Góc ngang thứ nhất (Side View 1) và Camera 4 – Góc ngang thứ hai (Side View 2)):**
  - **Hệ tọa độ gốc `O(0, 0, 0)`** tại tâm đáy chai ở vị trí tham chiếu trên mặt băng chuyền; điểm nhắm quy ước là điểm giữa thân chai theo chiều cao `B = (0, 0, 11)` cm.
  - **Vị trí đối xứng qua mặt phẳng `Oyz` (cùng nằm phía sau băng chuyền `+Oy`):**
    - **Camera 3 (Side View 1 – phía hạ lưu):** Tọa độ tâm quang học `C3 = (−20, 50, 3)` cm (lệch trái `20 cm`, phía sau `50 cm`, cao `3 cm` so với băng chuyền), vectơ hướng ngắm `(20, −50, 8)`, góc lệch phương vị `21,80°` về phía `+Ox`.
    - **Camera 4 (Side View 2 – phía thượng lưu):** Tọa độ tâm quang học `C4 = (20, 50, 3)` cm (lệch phải `20 cm`, phía sau `50 cm`, cao `3 cm` so với băng chuyền), vectơ hướng ngắm `(−20, −50, 8)`, góc lệch phương vị `21,80°` về phía `−Ox`.
  - **Quan hệ hình học của cặp Camera 3 & 4:**
    - Khoảng cách nằm ngang đến tâm chai: **53,85 cm**; khoảng cách không gian tới điểm ngắm `B`: **54,44 cm**.
    - Góc ngẩng trục nhìn so với mặt phẳng ngang: **8,45°** (do tâm camera cao `3 cm` nhắm lên điểm `B` cao `11 cm`).
    - Góc giữa hai hướng quan sát 3D khi cùng ngắm `B`: **43,11°** (nếu chiếu lên mặt phẳng ngang, độ lệch phương vị là **43,60°**), tạo hai góc nhìn xiên ngang bổ trợ hai phía thân chai.
- **Cấu hình ghi hình & chiếu sáng:**
  - **Cảm biến & ống kính:** Camera chính `48 MP`, khẩu độ `f/1.6`, độ phóng đại **Zoom 1,5×** (tiêu cự quy đổi ở mức 1× là `26 mm`, ở 1,5× là **39 mm** theo hệ 35 mm).
  - **Định dạng video:** Quay ngang (**landscape 16:9**), độ phân giải tham chiếu **4K UHD (`3840 × 2160` pixel)**, tốc độ **60 FPS**, mã hóa **HEVC / H.265**.
  - **Góc nhìn & vùng nhìn lý thuyết (tại mặt phẳng vuông góc trục ngắm qua `B`):** Góc nhìn ước lượng **`49,6°` ngang × `29,1°` dọc**; vùng nhìn lý thuyết **`50,25 × 28,27` cm**.
  - **Chiếu sáng:** **Đèn nền ánh sáng trắng** bố trí **phía sau chai, cách chai 10 cm**.
- **Đặc thù quang học cần xử lý:**
  - Thân chai có đường cong, gân định hình và hoạt động như một thấu kính trụ, gây biến dạng hình học, dải phản xạ lóa sáng gương dọc hai mép thành chai và tán sắc phức tạp tại vùng đáy chai.
  - Môi trường **chất lỏng trong suốt màu đỏ** làm giảm độ tương phản của dị vật màu tối/đỏ nhỏ (`nhỏ đỏ`, `vật thể đen`) cũng như dị vật bán trong suốt (`màng nhựa trong suốt và nhiều dị vật`) và phát sinh bọt khí động học khi băng chuyền chuyển động.

---

## 2. Bộ dữ liệu Phân hệ Thân chai (52 Video Băng chuyền)

- **Tổng quy mô:** **52 chuỗi video** băng chuyền ở góc nhìn ngang, tổng cộng **6.934 khung hình ROI** đạt chuẩn cổng kiểm soát chất lượng hình học.
- **Phân bố danh mục (5 nhóm):**
  1. **Nhóm mẫu chuẩn sạch (`bình thường`):** **20 video** (**2.713 khung hình ROI** chuẩn hóa).
  2. **Bốn nhóm mẫu chứa dị vật đã xác nhận:** **32 video** với **4.112 khung hình** được gán nhãn thực tế chi tiết tới từng khung hình (**3.288 khung hình** xuất hiện dị vật + **824 khung hình** sạch trước/sau khi dị vật đi vào vùng quan sát):
     - `nhỏ đỏ`: **8 video** / **1.002 khung hình**
     - `màng nhựa trong suốt và nhiều dị vật`: **5 video** / **659 khung hình**
     - `vật thể đen`: **8 video** / **817 khung hình**
     - `thành chai`: **11 video** / **1.634 khung hình**
- **Nguyên tắc phân hoạch chống rò rỉ dữ liệu (Video-Group Split):**
  - Toàn bộ việc chia tập Train / Validation / Test thực hiện **nghiêm ngặt ở cấp độ nhóm video**, tuyệt đối không chia ngẫu nhiên theo khung hình (tránh data leakage giữa các frame liền kề).
  - Khóa toàn vẹn dữ liệu, cấu hình và trọng số bằng mã băm **SHA-256**.
  - **Phân hoạch chuẩn (Fold 1):**
    - Huấn luyện (`train_normal`): **12 video sạch** (trích mẫu cách khoảng tối thiểu `100 ms`, tối đa `40 khung hình/video`, thu được **249–299 ROI**).
    - Hiệu chỉnh ngưỡng (`val_calibration`): **4 video sạch** (**425–782 khung hình ROI**, Fold 1 là **425 khung hình**).
    - Kiểm thử độc lập (`test`): **4 video sạch** (**629–630 khung hình**) + **32 video dị vật** (**4.112 khung hình**) = **36 video kiểm thử** (**4.741 khung hình** ở Fold 1: **3.288 dị vật**, **1.453 sạch**).
  - **Giao thức Kiểm định chéo xoay vòng 5-Fold (Cyclic 5-Fold Cross-Validation):**
    - 20 video chuẩn sạch chia thành **5 nhóm rời nhau $G_1, G_2, G_3, G_4, G_5$** (mỗi nhóm 4 video).
    - Ở mỗi Fold $k \in \{1..5\}$: huấn luyện mới hoàn toàn trên 3 nhóm (**12 video**), hiệu chỉnh ngưỡng trên 1 nhóm (**4 video**), kiểm thử độc lập trên nhóm sạch còn lại (**4 video**) kết hợp **32 video dị vật** (**36 video/Fold**, quy mô `~4.655` khung hình/Fold; Fold 1 trùng khớp 100% với phân hoạch cơ sở).
    - Cho phép đánh giá **Ngoại mẫu Độc lập (OOF)** trên toàn bộ **20/20 video chuẩn sạch (2.713 khung hình)**.

---

## 3. Pipeline Tiền xử lý, Ổn định Động học & Tái tạo ROI Hình học

### 3.1. Theo dõi vị trí và ổn định động học thân chai (Mục 3.2)
1. **Phân đoạn nền ngược sáng + lọc hình thái học:** Tách mặt nạ nhị phân toàn bộ vỏ chai khỏi nền băng chuyền.
2. **Ước lượng tư thế bằng PCA:** Trên mặt nạ vỏ chai, dùng Phân tích thành phần chính (PCA) với vectơ riêng chính $(v_x, v_y)$ để xác định tâm chai và góc nghiêng trục chính $\theta$ quy về $[-90^\circ, 90^\circ)$ (tránh bước nhảy giả ở biên $180^\circ$).
3. **Làm mượt quỹ đạo theo thời gian (EMA):**
   - Hệ số làm mượt tâm: $\alpha_{\text{center}} = 0.7$.
   - Hệ số làm mượt góc nghiêng: $\alpha_{\text{angle}} = 0.3$.
4. **Cổng kiểm soát chất lượng (Quality Gate):** Chỉ nhận khung hình nằm trọn vùng quan sát với tỷ lệ hiển thị (`bottle_visible_ratio`) $\ge 95\%$ và độ tin cậy bám vết (`tracking_confidence`) $\ge 0.35$.
5. **Biến đổi Affine $2 \times 3$:** Xoay và căn chỉnh thân chai về hệ quy chiếu thẳng đứng chuẩn hóa kích thước **$512 \times 256$ pixel** (cao $\times$ rộng, bảo toàn tỷ lệ $2:1$).

### 3.2. Tái tạo vùng chất lỏng động & tối ưu hóa mặt nạ kiểm định (Mục 3.3)
- **Tái tạo trực tiếp từ video nguồn qua siêu dữ liệu hình học (Metadata Backend):**
  - Toàn bộ thông số tư thế, ma trận Affine, cao độ mặt nước, mã băm SHA-256 video gốc và mặt nạ nhị phân nén không mất dữ liệu được lưu trong tệp siêu dữ liệu JSONL.
  - Khi huấn luyện và suy luận, hệ thống biến đổi Affine trực tiếp từ khung hình video nguồn về $512 \times 256$ và **xóa đen vùng ngoài mặt nạ**, đảm bảo độ trung thực pixel tuyệt đối mà không cần lưu hàng nghìn ảnh PNG trung gian.
- **Tham số cắt biên mặt nạ kiểm định hợp lệ (Inspection Mask):**
  - **Loại trừ biên trên mặt thoáng:** **4%** chiều cao cột nước (tránh gợn sóng ngấn nước — đã có camera xéo mặt nước phụ trách).
  - **Loại trừ viền thành trụ hai bên:** **8%** bề rộng mỗi bên (tránh dải khúc xạ dày ở mép thành chai hình trụ).
  - **Loại trừ vùng đáy lồi cánh hoa (`bottom_exclusion_ratio`):** **Nâng từ 8% lên 14%** chiều cao tính từ đáy chai để cô lập hoàn toàn vùng gân gia cường hình cánh hoa gây phản xạ tán sắc mạnh khi rung lắc (vùng này đã có phân hệ đáy chai giám sát).

---

## 4. Các Mô hình Đối sánh, Chuẩn hóa Bản đồ nhiệt & Quy tắc Ngưỡng

### 4.1. Thống nhất Backbone & Kiến trúc 4 Mô hình Học sâu Một lớp (Mục 1.7, 1.8, 3.4)
- Toàn bộ 4 mô hình học sâu dùng chung mạng xương sống tiền huấn luyện **ResNet-18** trên đầu vào **$512 \times 256 \times 3$**, kèm cơ chế **nhận thức mặt nạ (mask-aware)**:
  1. **PaDiM (Mask-aware):**
     - Trích xuất đặc trưng ghép nối từ 3 tầng tích chập đầu tiên (`layer1, layer2, layer3`) trên lưới **$128 \times 64$**, giảm chiều ngẫu nhiên xuống **$d = 100$**.
     - Chỉ ước lượng kỳ vọng $\mu_{ij}$ và ma trận hiệp phương sai điều chuẩn $\Sigma_{ij}$ tại các patch có tỷ lệ điểm ảnh hợp lệ $\ge 50\%$.
     - Điểm dị thường bằng khoảng cách Mahalanobis.
  2. **PatchCore (Mask-aware):**
     - Trích xuất đặc trưng cục bộ có gom cụm lân cận $3 \times 3$ từ `layer2` và `layer3` (**$d = 384$** trên lưới **$64 \times 32$**).
     - Lọc vector thuộc mặt nạ hợp lệ, nén bằng k-Center Greedy Coreset xuống tối đa **8.192 vector** (tỷ lệ nén **10%**).
     - Điểm dị thường tính bằng khoảng cách k-NN có hiệu chỉnh trọng số mật độ mềm (**$k = 9$**).
  3. **EfficientAD (Mask-aware):**
     - Mạng Student cục bộ + Autoencoder toàn cục (chiều tiềm ẩn **128**) học tái tạo đặc trưng mạng Teacher đóng băng (**192 kênh** trên lưới **$64 \times 32$**).
     - Cơ chế khai thác mẫu khó trực tuyến (online hard patch mining tại phân vị `0.99`) trong **1.200 bước** cập nhật.
     - Chuẩn hóa nội bộ hai bản đồ sai khác cục bộ và toàn cục theo phân vị $q_{0.90}$ và $q_{0.995}$ ước lượng trên **3 video chuẩn sạch tách rời** từ tập huấn luyện.
  4. **Reverse Distillation (Mask-aware):**
     - Bộ mã hóa đa tỉ lệ đóng băng (lưới $128 \times 64$, $64 \times 32$, $32 \times 16$) + nút cổ chai nhúng một lớp (**256 kênh**) + mạng giải mã đối xứng khôi phục ngược.
     - Hàm mất mát khoảng cách cosine có mặt nạ đa tỉ lệ.
     - Quy trình huấn luyện **hai pha**: (i) chọn epoch tối ưu trên tập giám sát nội bộ tách rời theo video, (ii) huấn luyện lại trên toàn bộ **12/12 video** chuẩn sạch.
- **3 Phương pháp Thị giác Máy tính Cổ điển đối chứng:** `CV_Reference` (trung vị cường độ & độ lệch tuyệt đối trung vị MAD), `CV_Gradient` (sai khác biên độ đạo hàm), `CV_DoG` (bộ lọc hiệu hai phân phối Gaussian đa tỉ lệ).

### 4.2. Nội suy Chuẩn hóa theo Mặt nạ & Quy tắc Khóa ngưỡng
- **Nội suy song tuyến tính & Làm mịn Gaussian chuẩn hóa theo mặt nạ ($\sigma = 2.0$):** Khi phóng đại bản đồ nhiệt về $512 \times 256$, **chỉ các vùng/pixel nằm trong mặt nạ hợp lệ mới đóng góp trọng số nội suy**, triệt tiêu hoàn toàn hiện tượng suy giảm tín hiệu do nền đen bên ngoài mặt nạ lan truyền vào sát ranh giới thành chai.
- **Điểm dị thường cấp khung hình:** Lấy giá trị cực đại (`max`) trên bản đồ nhiệt đã chuẩn hóa mặt nạ.
- **Chiến lược khóa ngưỡng quyết định $\tau$ (`video_mean_q99`):** Tính phân vị thứ **99** của điểm dị thường trên từng video sạch thuộc tập hiệu chỉnh (`val_calibration`, 4 video), sau đó lấy trung bình cộng qua các video. Ngăn chặn 1 video dao động sáng mạnh chi phối ngưỡng cắt.

---

## 5. Kết quả Định lượng Thực nghiệm (Mục 4.12, 4.13, 4.16)

### 5.1. Đối sánh trên Phân hoạch Chuẩn (Fold 1 — 36 video: 32 lỗi + 4 sạch, 4.741 khung hình: 3.288 lỗi / 1.453 sạch)
| Mô hình | Ngưỡng $\tau$ | TP / FP / FN / TN | Recall (%) | Specificity (%) | Precision (%) | F1-Score (%) | Balanced Acc (%) | Recall@Spec99% | AUROC | AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|
| **CV_Reference** | – | – | 23,08 | 98,49 | – | 37,19 | 60,78 | – | 0.6432 | 0.8308 |
| **CV_Gradient** | – | – | – | – | – | 52,34 | – | – | 0.5774 | – |
| **CV_DoG** | – | – | – | – | – | 65,57 | – | – | 0.6544 | – |
| **PaDiM** | 16.9183 | 2412 / 114 / 876 / 1339 | **73,36** | 92,15 | 95,49 | **82,97** | **82,76** | – | **0.8846** | 0.9475 |
| **Reverse Distillation** | 0.2305 | 2280 / 73 / 1008 / 1380 | 69,34 | **94,98** | **96,90** | 80,84 | 82,16 | **62,26%** | 0.8759 | **0.9506** |
| **PatchCore** | 3.1259 | 2302 / 130 / 986 / 1323 | 70,01 | 91,05 | 94,65 | 80,49 | 80,53 | 60,52% | 0.8643 | 0.9459 |
| **EfficientAD** | 0.6294 | 2422 / 451 / 866 / 1002 | **73,66** | 68,96 | – | 78,62 | 71,31 | – | 0.8357 | 0.9274 |

### 5.2. Kiểm định Chéo Xoay vòng 5-Fold (Mean ± Std) & Ngoại mẫu OOF
- **Giao thức đầy đủ (36 video/Fold: 32 video lỗi + 4 video sạch luân phiên, ~4.655 frames/Fold):**
  - **Reverse Distillation (#1 Balanced Acc, Spec, AUROC, AUPRC):** Balanced Acc **82,29% ± 1,07%**, Specificity **92,29% ± 6,96%**, F1 **82,29% ± 1,99%**, Recall **72,28% ± 4,97%**, AUROC **0.8835 ± 0.0156**, AUPRC **0.9563 ± 0.0094**.
  - **PatchCore (#2 Balanced Acc, Spec, AUROC, AUPRC):** Balanced Acc **80,48% ± 1,27%**, Specificity **88,37% ± 5,55%**, F1 **81,75% ± 1,72%**, Recall **72,60% ± 3,84%**, AUROC **0.8629 ± 0.0140**, AUPRC **0.9484 ± 0.0093**.
  - **PaDiM (#1 Recall & F1):** Recall **74,18% ± 3,57%**, F1 **82,34% ± 1,57%**, Balanced Acc **79,99% ± 1,67%**, Specificity **85,80% ± 5,67%**, AUROC **0.8615 ± 0.0171**, AUPRC **0.9405 ± 0.0087**.
  - **EfficientAD:** Balanced Acc **71,98% ± 1,30%**, F1 **78,45% ± 2,96%**, Recall **72,45% ± 6,97%**, Specificity **71,52% ± 9,53%**, AUROC **0.8271 ± 0.0171**, AUPRC **0.9294 ± 0.0096**.
- **Giao thức 32 video dị vật cố định qua 5 Fold (4.112 frames/Fold: 3.288 lỗi, 824 sạch nội tại):**
  - **Reverse Distillation:** Balanced Acc **82,41% ± 2,39%**, Specificity **92,55% ± 8,81%**, F1 **82,94% ± 2,38%**, AUROC **0.8784 ± 0.0040**, AUPRC **0.9706 ± 0.0012**.
  - **PatchCore:** Balanced Acc **80,69% ± 1,07%**, Specificity **88,79% ± 5,42%**, F1 **82,73% ± 1,93%**, AUROC **0.8583 ± 0.0043**, AUPRC **0.9656 ± 0.0012**.
  - **PaDiM:** Balanced Acc **79,06% ± 1,37%**, Specificity **83,93% ± 4,68%**, F1 **83,22% ± 1,97%**, Recall **74,18% ± 3,57%**, AUROC **0.8420 ± 0.0120**, AUPRC **0.9547 ± 0.0036**.
- **Đánh giá Ngoại mẫu Độc lập (OOF) trên 20/20 Video Sạch (2.713 frames):**
  - **Reverse Distillation:** OOF Specificity **91,67%** (`2.487/2.713` TN, `226` FP, FPR **8,33%**; Fold Mean **92,68% ± 5,86%**).
  - **PaDiM:** OOF Specificity **88,39%** (`2.398/2.713` TN, `315` FP, FPR **11,61%**; Fold Mean **89,33% ± 10,33%**).
  - **PatchCore:** OOF Specificity **87,21%** (`2.366/2.713` TN, `347` FP, FPR **12,79%**; Fold Mean **88,72% ± 8,21%**).

### 5.3. Phân tích Hiệu năng theo Nhóm Hình thái Dị vật (5-Fold) & Khung hình Đặc trưng
1. **Bình thường (`bình thường` — ví dụ `IMG_0944.MOV #115`):**
   - Toàn cột chất lỏng sạch duy trì năng lượng thấp đồng nhất nhờ cắt 14% đáy và 8% thành trụ.
   - Điểm số các mô hình đều nằm sâu dưới ngưỡng: PaDiM `10,618 (< 16,918)`, PatchCore `2,691 (< 3,126)`, EfficientAD `0,567 (< 0,629)`, Reverse Distillation `0,148 (< 0,230)` $\rightarrow$ **4/4 TN**.
2. **Vật thể đen (`vật thể đen` — 8 video, 817 frames; ví dụ `IMG_0967.MOV #15`):**
   - Reverse Distillation: Balanced Acc **85,11% ± 2,50%**, F1 **83,80% ± 1,12%**, Recall **73,40% ± 0,80%**, Specificity **96,82% ± 5,61%**, AUROC **0.9066 ± 0.0198**, AUPRC **0.9554 ± 0.0092**. PaDiM đạt AUROC **0.9205 ± 0.0074**.
   - Tại `#15`, điểm vượt >2× ngưỡng: PaDiM `37,674`, PatchCore `6,603`, EfficientAD `1,565`, Reverse Distillation `0,497`.
3. **Dị vật nhỏ đỏ (`nhỏ đỏ` — 8 video, 1.002 frames; ví dụ `IMG_0969.MOV #111`):**
   - Reverse Distillation: Balanced Acc **82,95% ± 1,11%**, F1 **79,60% ± 1,89%**, Recall **66,18% ± 2,68%**, Specificity **99,72% ± 0,62%**, AUROC **0.8570 ± 0.0066**, AUPRC **0.9761 ± 0.0011**.
   - PatchCore: Specificity **100,00% ± 0,00%**, AUPRC **0.9767 ± 0.0027**.
4. **Màng nhựa trong suốt và nhiều dị vật (`màng nhựa trong suốt và nhiều dị vật` — 5 video, 659 frames; ví dụ `IMG_0988.MOV #29`):**
   - PatchCore dẫn đầu: Balanced Acc **86,65% ± 2,33%**, Recall **75,37% ± 8,09%**, Specificity **97,92% ± 4,13%**, F1 **85,57% ± 4,76%**, AUROC **0.9436 ± 0.0048**, AUPRC **0.9895 ± 0.0009**.
5. **Dị vật bám thành chai (`thành chai` — 11 video, 1.634 frames; ví dụ `IMG_0990.MOV #105`):**
   - Reverse Distillation dẫn đầu: Recall **83,67% ± 4,23%**, Specificity **81,95% ± 19,10%**, F1 **89,30% ± 0,88%**, Balanced Acc **82,81% ± 7,54%**, AUROC **0.8912 ± 0.0108**, AUPRC **0.9791 ± 0.0021**.
   - Tại `#105`, dị vật nằm sát mép biên trái: PaDiM giảm nhẹ xuống `16,266` (sát dưới ngưỡng `16,918`), nhưng nhờ nội suy chuẩn hóa mặt nạ, Reverse Distillation (`0,296 > 0,230`), PatchCore (`3,161 > 3,126`) và EfficientAD (`0,654 > 0,629`) đều bắt chính xác (**TP**).

### 5.4. Benchmark Độ phức tạp & Thông lượng trên GPU NVIDIA Tesla T4 ($512 \times 256 \times 3$, batch = 1)
- **PaDiM (ResNet-18, $d=100$, lưới $128 \times 64$):** `3.6 GFLOPs` | Latency **14,80 ms/frame** | **67,5 FPS**.
- **EfficientAD (ResNet-18 + PDN + AE):** `4.2 GFLOPs` | Latency **17,11 ms/frame** | **58,4 FPS**.
- **Reverse Distillation (ResNet-18 + Bottleneck + Decoder):** `5.1 GFLOPs` | Latency **19,00 ms/frame** | **52,6 FPS**.
- **PatchCore Coreset 10% (ResNet-18, 8.192 mẫu lõi):** `3.8 GFLOPs` | Latency **20,31 ms/frame** | **49,2 FPS**.

---

## 6. Cơ chế Động học Không–Thời gian & Hướng Phát triển Cấp Sản phẩm (Mục 5.2, 5.14, 5.15, Chương 6)

- **Lý giải ~25–27% khung hình bỏ sót cục bộ (FN) qua quỹ đạo xoáy 3 chiều:**
  - Minh họa trên cùng video `nhỏ đỏ/IMG_0971.MOV`: ở frame `#106`, hạt dị vật xoay vào sát vùng khúc xạ tối của thành chai nên điểm nằm dưới ngưỡng (`PaDiM 10,945; PatchCore 2,361; EfficientAD 0,567; RD 0,148` — FN cục bộ); nhưng ở frame `#83` của chính chai đó khi hạt xoay ra vùng sáng, cả 4 mô hình đồng loạt phát hiện rõ nét (`PaDiM 29,493; PatchCore 4,365; EfficientAD 0,821; RD 0,369` — TP).
- **Cầu nối từ Frame-level sang Bottle-level Decision:**
  - Mỗi chai đi qua vùng quan sát được ghi nhận liên tục **80–120 khung hình** (trung bình xuất hiện **60–85 khung hình dương tính rõ nét** trên mỗi lượt chai lỗi).
  - Việc tích hợp bộ lọc tích lũy theo chuỗi thời gian (lấy cực đại phân vị hoặc bỏ phiếu đa số $K$-trên-$N$ khung hình) giúp chuyển hóa độ nhạy `72%–74%` ở cấp khung hình đơn lẻ thành độ tin cậy phân loại cấp sản phẩm hoàn chỉnh.
- **Định hướng & Kiến nghị tiếp theo:**
  - Đóng gói mô-đun tổng hợp phán quyết đa khung hình cấp sản phẩm kết hợp trực tiếp điểm của Reverse Distillation, PatchCore và PaDiM trên chuỗi `80–120` khung hình.
  - Chuẩn hóa bộ dữ liệu có gắn mã định danh chai (`Bottle ID`) và phiên chụp (`Session ID`) để kiểm thử độc lập ở cấp sản phẩm (mục tiêu Bottle-level Recall $\ge 99.5\%$, FAR $< 1.0\%$, Latency $< 40\text{ ms}$, chạy ổn định 72 giờ).
  - Tối ưu hóa suy luận TensorRT / ONNX Runtime trên thiết bị nhúng công nghiệp (NVIDIA Jetson Orin Nano) kết nối PLC qua Modbus TCP / Digital I/O, đồng thời nghiên cứu tích hợp mạng Spatio-Temporal VAD (3D-CNN `R(2+1)D` hoặc Video Transformers) để tự động phân biệt quỹ đạo bọt khí với dị vật lơ lửng.
