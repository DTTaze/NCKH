# Tóm Tắt Nội Dung Đưa Vào Slide Báo Cáo NCKH: Hệ Thống Kiểm Định Ngoại Quan Chai Nước 3 Phân Hệ

> **Nguồn đối chiếu duy nhất:** [De_tai_33_Bao_cao_tong_ket_3_phan_he.tex](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/De_tai_33_Bao_cao_tong_ket_3_phan_he.tex) (90 trang PDF).  
> **Lưu ý khi làm slide:** Các số liệu, cấu hình, công thức và đường dẫn ảnh dưới đây được trích xuất nguyên bản từ báo cáo tổng kết mới nhất.

---

## Mục Lục Slide Đề Xuất (16 Slides)

1. **Slide 1:** Trang bìa — Thông tin đề tài & Nhóm thực hiện
2. **Slide 2:** Bối cảnh thực tế & Ba thách thức cốt lõi của bài toán
3. **Slide 3:** Mục tiêu nghiên cứu & Đặc tả đối tượng sản phẩm
4. **Slide 4:** Kiến trúc tổng thể 3 phân hệ & Bố trí Camera / Chiếu sáng 3D
5. **Slide 5:** Phân hệ Thân chai (1/3) — Tập dữ liệu & Quy trình tiền xử lý ROI + Mặt nạ
6. **Slide 6:** Phân hệ Thân chai (2/3) — 4 mô hình học sâu & Baseline CV cổ điển
7. **Slide 7:** Phân hệ Thân chai (3/3) — Kết quả 5-Fold CV, OOF, Định tính & Hạn chế góc khuất 3D
8. **Slide 8:** Phân hệ Đáy chai (1/2) — Đặc thù quang học, Dữ liệu & Pipeline YOLOv8n-seg + PatchCore
9. **Slide 9:** Phân hệ Đáy chai (2/2) — Kết quả Coreset, Ma trận nhầm lẫn, Heatmap & Hạn chế
10. **Slide 10:** Phân hệ Mặt nước (1/2) — Đặc thù ngấn nước, Dữ liệu & Phân đoạn YOLOv8n-seg
11. **Slide 11:** Phân hệ Mặt nước (2/2) — Khảo sát Backbone, Coreset, Ngưỡng Youden & Kết quả Test
12. **Slide 12:** Tổng hợp & Đối sánh hiệu năng 3 phân hệ
13. **Slide 13:** Vai trò bổ trợ lẫn nhau & Phân tích độ trễ / Tài nguyên (Tesla T4)
14. **Slide 14:** Đề xuất cơ chế kết hợp quyết định ở cấp độ sản phẩm
15. **Slide 15:** Giới hạn thực nghiệm & Khả năng tái lập kết quả
16. **Slide 16:** Kết luận & Định hướng phát triển tiếp theo

---

## PHẦN 1: MỞ ĐẦU & KIẾN TRÚC HỆ THỐNG

### Slide 1: Trang Bìa
- **Tên đề tài:** **NGHIÊN CỨU PHƯƠNG PHÁP PHÁT HIỆN SẢN PHẨM LỖI SỬ DỤNG AI**
- **Đơn vị:** Khoa Công nghệ Thông tin 2 — Học viện Công nghệ Bưu chính Viễn thông (PTIT)
- **Sinh viên thực hiện:** Đặng Thành Tài (Chủ trì), Hoàng Thiên Bảo, Lê Trung Kiên
- **Giảng viên hướng dẫn:** ThS. Huỳnh Cao Nguyên

---

### Slide 2: Bối Cảnh & Ba Thách Thức Cốt Lõi
- **Bối cảnh công nghiệp:**
  - Kiểm định ngoại quan thủ công bằng mắt thường phụ thuộc vào thể lực và thị giác của nhân công, dễ bỏ sót dị vật kích thước nhỏ hoặc có độ tương phản thấp trên dây chuyền tốc độ cao.
  - Cần giải pháp **Thị giác máy tính + Học sâu phát hiện bất thường bán giám sát** (chỉ học từ mẫu sạch, không cần thu thập đủ mọi loại dị vật hiếm gặp).
- **Ba thách thức kỹ thuật chính của bài toán:**
  1. **Phân bố dị vật theo khối lượng riêng & Che khuất:** Dị vật chìm ở đáy chai, lơ lửng trong thân hoặc nổi tại mặt thoáng ngấn nước; một góc nhìn đơn lẻ dễ bị che khuất bởi gân thành chai hoặc độ sâu cột nước.
  2. **Nhiễu quang học phức tạp:** Thành chai PET bán trong suốt chứa chất lỏng màu đỏ trong suốt gây khúc xạ, phản xạ sáng cục bộ, lóa gân cánh hoa (*petaloid*) và bọt khí động học khi chai di chuyển.
  3. **Nguy cơ rò rỉ dữ liệu theo chuỗi video:** Các khung hình liền kề trong video có độ tương đồng rất cao; bắt buộc phải phân chia tập dữ liệu theo **nhóm video độc lập** khi huấn luyện và kiểm định.

---

### Slide 3: Mục Tiêu & Đặc Tả Đối Tượng Sản Phẩm
- **Đối tượng kiểm định:**
  - Chai nước PET bán trong suốt chứa chất lỏng màu đỏ trong suốt, dung tích **$330\text{ ml}$**.
  - Chiều cao chai **$22\text{ cm}$**, đường kính thân lớn nhất **$5\text{ cm}$**, mực chất lỏng cao **$16\text{ cm}$**.
  - Trạng thái trên băng chuyền: Di chuyển từ phải sang trái (**$-Ox$**), kiểm định **sau khi rót** và **trước khi bơm gas / đóng nắp**.
- **Thiết bị thu nhận:**
  - Cảm biến **$48\text{ MP}$**, chuẩn **$4\text{K UHD}$** ($2160 \times 3840$ dọc cho thân chai; $3840 \times 2160$ ngang cho đáy và mặt nước), **$60\text{ FPS}$**, mã hóa **HEVC/H.265**.
- **Mục tiêu:** Xây dựng và đánh giá định lượng độc lập **3 phân hệ quan sát bổ trợ** (Thân chai, Đáy chai, Mặt nước), đo độ trễ/tài nguyên và đề xuất phương án tích hợp cấp sản phẩm.

---

### Slide 4: Kiến Trúc 3 Phân Hệ & Bố Trí Camera / Chiếu Sáng 3D
- **Hệ tọa độ chuẩn (đơn vị $\text{cm}$, gốc $O(0,0,0)$ tại tâm đáy chai):**
  - **Camera $C_1(0, 0, 25)$ — Phân hệ Đáy chai:** Nhìn thẳng đứng từ trên xuống qua miệng chai, Zoom $1\times$ ($26\text{ mm}$), $f/2.4$, khóa nét sâu qua $16\text{ cm}$ dung dịch xuống đáy.
  - **Camera $C_2(0, 30, 30)$ — Phân hệ Mặt nước:** Ngắm điểm ngấn nước $S(0,0,16)$, khoảng cách $33{,}11\text{ cm}$, trục quang chúi $25{,}02^\circ$ dưới phương ngang ($64{,}98^\circ$ so với đứng; gá tay đòn nghiêng $30^\circ$), Zoom $2{,}2\times$ ($57{,}2\text{ mm}$), $f/2.8$.
  - **Camera $C_3(-20, 50, 3)$ & $C_4(20, 50, 3)$ — Phân hệ Thân chai:** Bố trí đối xứng qua mặt phẳng $Oyz$, ngắm tâm thân chai $B(0,0,11)$, khoảng cách $54{,}44\text{ cm}$, ngẩng $8{,}45^\circ$, phương vị $\pm 21{,}80^\circ$ (góc hợp giữa 2 camera $43{,}11^\circ$), Zoom $1{,}5\times$ ($39\text{ mm}$), $f/1.6$.
  - **Đèn nền $M(0, -10, 0)$:** Màn hình LED IPS trắng $27\text{ inch}$ ($59{,}71 \times 33{,}59\text{ cm}$, $1920 \times 1080$, $250\text{ cd/m}^2$, $100\text{ Hz}$), đặt cách tâm chai $10\text{ cm}$ về phía sau.
- **Hình ảnh minh họa bố trí 3D:**
  - [Góc nhìn 1 — Toàn cảnh buồng kiểm định](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_mo_phong/Hinh_2_2_goc_nhin_thu_1.png)
  - [Góc nhìn 2 — Trục quang & Đèn nền](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_mo_phong/Hinh_2_2_goc_nhin_thu_2.png)
  - [Góc nhìn 3 — Bố trí C3/C4 đối xứng](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_mo_phong/Hinh_2_2_goc_nhin_thu_3.png)
  - [Góc nhìn 4 — Tương quan khoảng cách](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_mo_phong/Hinh_2_2_goc_nhin_thu_4.png)

![Góc nhìn mô phỏng 3D hệ thống](images/hinh_anh_mo_phong/Hinh_2_2_goc_nhin_thu_1.png)

---

## PHẦN 2: PHÂN HỆ 1 — THÂN CHAI (QUAN SÁT NGANG)

### Slide 5: Phân Hệ Thân Chai — Dữ Liệu & Quy Trình Chuẩn Hóa ROI
- **Tập dữ liệu video ($52$ video = $6.934$ ROI $512 \times 256$):**
  - **$20$ video mẫu sạch:** $2.713$ khung hình ROI chuẩn hóa.
  - **$32$ video chứa dị vật:** $4.112$ khung hình (gồm $3.288$ khung hình lỗi và $824$ khung hình sạch nội tại), chia 4 nhóm:
    - *Nhỏ đỏ* ($8$ video), *PET + nhiều dị vật* ($5$ video), *Vật thể đen* ($8$ video), *Thành chai* ($11$ video).
- **Quy trình tiền xử lý & Mặt nạ kiểm định:**
  1. **Theo dõi tư thế chai:** Trích xuất hướng bằng **PCA** (hiệu chỉnh góc `wrap90`), làm mượt quỹ đạo bằng **EMA** ($\alpha = 0{,}7$ cho tâm, $0{,}3$ cho góc).
  2. **Cổng chất lượng (Quality Gate):** Chỉ giữ khung hình có chai hiện diện $\ge 95\%$ và độ tin cậy phân đoạn $\ge 0{,}35$.
  3. **Biến đổi Affine $512 \times 256$:** Căn chỉnh thẳng đứng vùng chất lỏng dựa trên siêu dữ liệu video nguồn.
  4. **Mặt nạ loại trừ nhiễu biên:** Cắt bỏ **$4\%$** phía trên (ngấn nước), **$8\%$** mỗi bên trái/phải (khúc xạ thành chai), **$14\%$** phía dưới (đế dày) $\rightarrow$ giữ lại vùng lõi **$84\%$ rộng $\times$ $82\%$ cao**.
- **Hình ảnh minh họa:** [Quy trình trích xuất ROI & Mặt nạ 14% trên mẫu sạch](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_luong_quay_ngang/Hinh_3_3_quy_trinh_ROI_mat_na_14_mau_sach_TN.png)

![Quy trình trích xuất ROI và mặt nạ 14%](images/hinh_anh_luong_quay_ngang/Hinh_3_3_quy_trinh_ROI_mat_na_14_mau_sach_TN.png)

---

### Slide 6: Phân Hệ Thân Chai — 4 Mô Hình Học Sâu & Baseline Cổ Điển
- **Cơ chế Mask-Aware (dùng backbone ResNet-18):**
  - Cả 4 mô hình chỉ tính điểm bất thường bên trong vùng mặt nạ kiểm định (nội suy song tuyến tính + làm mượt Gaussian $\sigma = 2{,}0$ chuẩn hóa theo mặt nạ).
  - Ngưỡng quyết định: `video_mean_q99` (phân vị $99\%$ trung bình theo video trên tập hiệu chỉnh sạch).
- **4 kiến trúc học sâu đối sánh:**
  1. **PaDiM:** Mô hình hóa phân phối Gaussian đa biến tại mạng lưới $128 \times 64$ ($d = 100$ chiều), đo khoảng cách Mahalanobis.
  2. **PatchCore:** Trích xuất đặc trưng $64 \times 32$ ($d = 384$), nén Coreset $10\%$ ($\le 8.192$ vectơ), tìm $k=9$ láng giềng gần nhất.
  3. **EfficientAD:** Mạng Teacher ($192$ kênh) – Student – Autoencoder ($128$ kênh), huấn luyện $1.200$ bước.
  4. **Reverse Distillation (RD):** Encoder đa tỉ lệ $\rightarrow$ Bottleneck ($256$) $\rightarrow$ Decoder tái tạo nghịch đảo, tính sai khác cosin.
- **Đối sánh với Thị giác máy tính cổ điển (trên Fold 1 — $36$ video / $4.741$ khung hình):**
  - *Tham chiếu trung vị:* AUROC **$0{,}6432$**, F1 **$37{,}19\%$** (Recall $23{,}08\%$, Spec $98{,}49\%$).
  - *Biên độ đạo hàm:* AUROC **$0{,}5774$**, F1 **$52{,}34\%$**.
  - *Lọc hiệu Gaussian đa tỉ lệ (DoG):* AUROC **$0{,}6544$**, F1 **$65{,}57\%$**.
  - $\rightarrow$ Các phương pháp học sâu vượt trội hoàn toàn (AUROC đạt $0{,}8271 - 0{,}8835$, F1 đạt $78{,}45\% - 82{,}34\%$).

---

### Slide 7: Phân Hệ Thân Chai — Kết Quả 5-Fold CV, OOF & Phân Tích Quỹ Đạo 3D
- **Kết quả Kiểm định chéo 5-Fold theo nhóm video ($12$ train / $4$ val / $4$ test sạch + $32$ test lỗi mỗi lượt) & OOF ($20$ video sạch = $2.713$ khung hình):**

| Mô hình | Recall (%) | Specificity (%) | F1-Score (%) | Balanced Acc (%) | AUROC | OOF Spec (%) | Độ trễ T4 (ms) | Thông lượng (FPS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Reverse Distillation** | $72{,}28 \pm 4{,}97$ | **$92{,}29 \pm 6{,}96$** | $82{,}29 \pm 1{,}99$ | **$82{,}29 \pm 1{,}07$** | **$0{,}8835 \pm 0{,}0156$** | **$91{,}67$** | $19{,}00$ | $52{,}6$ |
| **PatchCore** | $72{,}60 \pm 3{,}84$ | $88{,}37 \pm 5{,}55$ | $81{,}75 \pm 1{,}72$ | $80{,}48 \pm 1{,}27$ | $0{,}8629 \pm 0{,}0140$ | $87{,}21$ | $20{,}31$ | $49{,}2$ |
| **PaDiM** | **$74{,}18 \pm 3{,}57$** | $85{,}80 \pm 5{,}67$ | **$82{,}34 \pm 1{,}57$** | $79{,}99 \pm 1{,}67$ | $0{,}8615 \pm 0{,}0171$ | $88{,}39$ | **$14{,}80$** | **$67{,}5$** |
| **EfficientAD** | $72{,}45 \pm 6{,}97$ | $71{,}52 \pm 9{,}53$ | $78{,}45 \pm 2{,}96$ | $71{,}98 \pm 1{,}30$ | $0{,}8271 \pm 0{,}0171$ | $84{,}59$ | $17{,}11$ | $58{,}4$ |

- **Nhận xét trọng tâm:**
  - **Reverse Distillation** cân bằng tốt nhất: AUROC ($0{,}8835$), Balanced Acc ($82{,}29\%$) và OOF Spec ($91{,}67\%$) cao nhất; AUPRC đạt **$0{,}9563 \pm 0{,}0094$**.
  - **PaDiM** có Recall ($74{,}18\%$), F1 ($82{,}34\%$) và tốc độ nhanh nhất ($14{,}80\text{ ms}$ $\rightarrow$ $67{,}5\text{ FPS} > 60\text{ FPS}$ của camera).
  - **Hiện tượng góc khuất 3D (hạn chế cấp khung hình):** Khi dị vật xoay vào vùng biên thành chai hoặc vùng khuất, khung hình đơn lẻ có thể cho FN, nhưng xuất hiện rõ ở các khung hình kế tiếp khi chai di chuyển/xoay $\rightarrow$ cần tổng hợp quyết định ở **cấp độ chuỗi video / sản phẩm**.
- **Hình ảnh minh họa đề xuất:**
  - [Đối sánh mẫu sạch & vật thể đen](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_luong_quay_ngang/Hinh_4_6a_doi_sanh_sach_va_vat_the_den.png)
  - [Đối sánh nhỏ đỏ & nhựa trong](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_luong_quay_ngang/Hinh_4_6b_doi_sanh_nho_do_va_nhua_trong.png)
  - [Dị vật sát biên thành chai (TP)](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_luong_quay_ngang/Hinh_4_7_di_vat_sat_bien_thanh_chai_TP.png)
  - [Quỹ đạo xoay 3D IMG_0971: FN sang TP](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/hinh_anh_luong_quay_ngang/Hinh_5_2_quy_dao_xoay_3D_IMG_0971_FN_vs_TP.png)

![Đối sánh mẫu sạch và vật thể đen](images/hinh_anh_luong_quay_ngang/Hinh_4_6a_doi_sanh_sach_va_vat_the_den.png)

---

## PHẦN 3: PHÂN HỆ 2 — ĐÁY CHAI (QUAN SÁT THẲNG ĐỨNG TỪ TRÊN XUỐNG)

### Slide 8: Phân Hệ Đáy Chai — Đặc Thù Quang Học & Pipeline Kết Hợp
- **Đặc thù bài toán:**
  - Nhắm vào dị vật có khối lượng riêng lớn hơn nước lắng đọng tại rãnh múi cánh hoa (*petaloid*) và trung tâm đĩa đáy (mảnh thủy tinh, cặn đen, màng nhựa trong suốt).
  - Camera 1 nhìn thẳng $90^\circ$ từ miệng chai (cao $25\text{ cm}$, khẩu độ $f/2.4$, Zoom $1\times$, $4\text{K}$), lấy nét sâu qua $16\text{ cm}$ cột chất lỏng màu đỏ.
- **Tập dữ liệu:** **$31$ ảnh tĩnh $4\text{K}$** gồm **$4$ mẫu sạch** và **$27$ mẫu có dị vật**.
- **Quy trình 2 giai đoạn:**
  1. **Phân đoạn vùng quan tâm bằng `YOLOv8n-seg`:** Huấn luyện $50\text{ epochs}$ ($66{,}32\text{ s}$ trên Tesla T4, đầu vào $640 \times 640$, `batch=4`). Đạt **Mask $\text{mAP50} = 0{,}995$**, **$\text{mAP50-95} = 0{,}796$**. Cắt vùng đĩa đáy $512 \times 512$ (có mặt nạ tròn dự phòng).
  2. **Phát hiện bất thường bằng `PatchCore` (WideResNet-50-2):** Xây dựng Memory Bank $235.200$ vectơ ($1.378{,}1\text{ MB}$), nén bằng lấy mẫu lõi **Coreset**. Ngưỡng $\tau = 2{,}296$ tối ưu theo chỉ số $F_2$ để ưu tiên độ nhạy.
- **Hình ảnh minh họa:**
  - [Mẫu dữ liệu đáy chai](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/bottom_samples.png)
  - [Kết quả phát hiện vùng đáy YOLOv8-seg](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/bottom_bbox_samples.png)

![Kết quả phát hiện vùng đáy YOLOv8-seg](images/bottom_bbox_samples.png)

---

### Slide 9: Phân Hệ Đáy Chai — Kết Quả Coreset, Ma Trận Nhầm Lẫn & Hạn Chế
- **Khảo sát tỷ lệ giữ lại Coreset:**
  - **Coreset $1\%$** ($2.352$ vectơ, dung lượng **$13{,}78\text{ MB}$**, thời gian xây dựng **$132{,}06\text{ s}$**) đạt cùng hiệu năng phát hiện với Coreset $20\%$ ($47.040$ vectơ, $275{,}62\text{ MB}$, $2.635{,}03\text{ s}$), giúp tiết kiệm tối đa bộ nhớ và thời gian dựng ngân hàng đặc trưng.
- **Kết quả định lượng trên $31$ mẫu kiểm định (tại ngưỡng tối ưu):**
  - **AUROC:** **$88{,}89\%$**
  - **Recall (Độ nhạy):** **$96{,}30\%$** (**$26/27$ TP**, $1$ FN)
  - **Specificity (Độ đặc hiệu):** **$50{,}00\%$** (**$2/4$ TN**, $2$ FP)
  - **Precision:** **$92{,}86\%$** | **F1-Score:** **$94{,}55\%$** | **F2-Score:** **$95{,}59\%$** | **Accuracy:** **$90{,}32\%$** | **Balanced Acc:** **$73{,}15\%$**
- **Phân tích lỗi & Hướng khắc phục:**
  - **$1$ ca bỏ sót (FN):** Mảnh màng nhựa mỏng trong suốt nằm sát đáy dưới lớp nước đỏ $16\text{ cm}$ $\rightarrow$ độ tương phản quá yếu.
  - **$2$ ca báo giả (FP):** Phản xạ lóa sáng cục bộ tại gân cánh hoa *petaloid* trên mẫu sạch.
  - **Đề xuất:** Lắp kính lọc phân cực tròn (**CPL Filter**) và nguồn sáng LED vòng khuếch tán đồng nhất; bổ sung thêm mẫu sạch và đo độ trễ suy luận riêng của mô hình.
- **Hình ảnh minh họa:** [Bản đồ nhiệt định vị dị vật đáy chai PatchCore](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/bottom_heatmap.png)

![Bản đồ nhiệt dị vật đáy chai](images/bottom_heatmap.png)

---

## PHẦN 4: PHÂN HỆ 3 — MẶT NƯỚC (GÓC NHÌN NGHIÊNG QUA MIỆNG CHAI)

### Slide 10: Phân Hệ Mặt Nước — Đặc Thù Ngấn Nước, Dữ Liệu & YOLOv8n-seg
- **Đặc thù bài toán:**
  - Ngấn nước là ranh giới tiếp xúc ba pha (PET – chất lỏng – không khí), bề mặt cong do sức căng bề mặt và dao động khi băng tải chạy.
  - Nơi tập trung dị vật nhẹ/nổi: giấy vụn, màng băng keo, sợi chỉ dệt, mảnh thủy tinh nhỏ, góc nghiêng bất thường.
  - Camera 2 đặt xiên **$30^\circ$** (cao $30\text{ cm}$, cách tâm ngang $30\text{ cm}$), Zoom **$2{,}2\times$**, khẩu độ **$f/2.8$** để tránh phản xạ lóa gương trực diện.
- **Tập dữ liệu ($57$ ảnh gốc $4\text{K}$):**
  - **Train:** $9$ ảnh mẫu sạch $\rightarrow$ tăng cường hình học & sáng/tối thành **$270$ ảnh**.
  - **Validation:** $24$ ảnh ($3$ sạch + $21$ dị vật).
  - **Test độc lập:** $24$ ảnh ($3$ sạch + $21$ dị vật: $5$ mảnh thủy tinh, $4$ giấy vụn, $4$ băng keo, $4$ góc nghiêng, $4$ sợi chỉ mảnh).
- **Phân đoạn vùng ngấn nước (`YOLOv8n-seg`):**
  - $3{,}26\text{ triệu}$ tham số, $11{,}5\text{ GFLOPs}$, huấn luyện $80\text{ epochs}$ ($71{,}95\text{ s}$).
  - Kết quả: **Mask $\text{mAP50} = 0{,}9950$**, **$\text{mAP50-95} = 0{,}7240$**, độ trễ suy luận **$28{,}2\text{ ms/ảnh}$** trên Tesla T4.
- **Hình ảnh minh họa:**
  - [Biểu đồ huấn luyện YOLOv8n-seg mặt nước](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/water_yolo_results.png)
  - [Kết quả phân đoạn vùng ngấn nước](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/water_bbox_samples.png)

![Kết quả phân đoạn ngấn nước YOLOv8n-seg](images/water_bbox_samples.png)

---

### Slide 11: Phân Hệ Mặt Nước — Khảo Sát Backbone, Coreset & Kết Quả Test
- **Đối sánh Backbone (trung bình 5 random seeds):**
  - **WideResNet-50-2:** AUROC **$98{,}2 \pm 0{,}3\%$**, F1 **$93{,}0 \pm 0{,}4\%$**, độ trễ **$55{,}0\text{ ms}$** (vượt trội hơn **ResNet-50**: AUROC $96{,}4 \pm 0{,}5\%$, F1 $90{,}8 \pm 0{,}8\%$, độ trễ $38{,}4\text{ ms}$).
- **Khảo sát Coreset trên PatchCore (Memory Bank gốc: $211.680$ vectơ, $1.536$ chiều, $1.240{,}31\text{ MB}$):**

| Tỷ lệ giữ lại | Số vectơ | Dung lượng (MB) | Thời gian dựng (s) | AUROC (%) | Recall (%) | Độ trễ (ms/ảnh) | Thông lượng (ảnh/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$1\%$** | $2.116$ | $12{,}40$ | $106{,}8$ | $96{,}8$ | $90{,}5$ | **$20{,}9$** | **$47{,}8$** |
| **$5\%$** | $10.584$ | $62{,}02$ | $533{,}1$ | $97{,}6$ | **$95{,}2$** | $35{,}2$ | $28{,}4$ |
| **$10\%$** | $21.168$ | $124{,}03$ | $1.066{,}1$ | $98{,}2$ | **$95{,}2$** | $55{,}0$ | $18{,}2$ |
| **$20\%$** | $42.336$ | $248{,}06$ | $2.130{,}5$ | **$98{,}4$** | **$95{,}2$** | $81{,}3$ | $12{,}3$ |

- **Kết quả Test độc lập ($24$ ảnh) với ngưỡng Youden $\tau = 2{,}1704$ (khảo sát qua 9 phương pháp):**
  - **AUROC:** **$98{,}39\%$** | **Recall:** **$95{,}24\%$** (**$20/21$ TP**, $1$ FN sợi chỉ) | **F1-Score:** **$93{,}02\%$** | **F2-Score:** **$94{,}34\%$** | **Precision:** **$90{,}91\%$** | **Specificity:** **$33{,}33\%$** ($1/3$ TN, $2$ FP do bọt khí và dao động ngấn nước).
  - **Theo từng nhóm dị vật:** Mảnh thủy tinh **$5/5$ ($100\%$)**, Giấy vụn **$4/4$ ($100\%$)**, Băng keo **$4/4$ ($100\%$)**, Góc nghiêng **$4/4$ ($100\%$)**, Sợi chỉ mảnh **$3/4$ ($75{,}0\%$)**.
- **Hình ảnh minh họa:** [Bản đồ nhiệt định vị dị vật mặt nước](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/images/water_heatmap.png)

![Bản đồ nhiệt dị vật mặt nước](images/water_heatmap.png)

---

## PHẦN 5: TỔNG HỢP 3 PHÂN HỆ, ĐỘ TRỄ, GIỚI HẠN & KẾT LUẬN

### Slide 12: Bảng Đối Sánh Tổng Hợp 3 Phân Hệ
*(Nhấn mạnh phạm vi dữ liệu & đơn vị đánh giá khác nhau giữa 3 phân hệ)*

| Tiêu chí | Phân hệ 1: Thân chai | Phân hệ 2: Đáy chai | Phân hệ 3: Mặt nước |
| :--- | :--- | :--- | :--- |
| **Góc quan sát** | Ngang thân chai (đối xứng 2 bên) | Thẳng đứng $90^\circ$ qua miệng | Nghiêng xiên $30^\circ$ qua miệng |
| **Đơn vị đánh giá** | Khung hình ROI ($512 \times 256$) | Ảnh tĩnh $4\text{K}$ (ROI $512 \times 512$) | Ảnh tĩnh $4\text{K}$ (ROI ngấn nước) |
| **Tập dữ liệu** | $52$ video ($6.934$ ROI: $20$ sạch, $32$ lỗi) | $31$ ảnh ($4$ sạch, $27$ dị vật) | $57$ ảnh gốc ($270$ aug, $24$ val, $24$ test) |
| **Kiến trúc chủ đạo** | Mask-Aware RD / PaDiM / PatchCore / EfficientAD | `YOLOv8n-seg` + `PatchCore` (WRN-50-2) | `YOLOv8n-seg` + `PatchCore` (WRN-50-2) |
| **AUROC** | **$0{,}8835$** (RD, 5-Fold) | **$0{,}8889$** ($88{,}89\%$) | **$0{,}9839$** ($98{,}39\%$, Test độc lập) |
| **Recall / F1** | $72{,}28\%$ / $82{,}29\%$ (RD) <br> $74{,}18\%$ / $82{,}34\%$ (PaDiM) | **$96{,}30\%$** ($26/27$) / **$94{,}55\%$** | **$95{,}24\%$** ($20/21$) / **$93{,}02\%$** |
| **Specificity** | **$92{,}29\%$** (5-Fold) / **$91{,}67\%$** (OOF) | $50{,}00\%$ ($2/4$) | $33{,}33\%$ ($1/3$) |

---

### Slide 13: Vai Trò Bổ Trợ & Chi Phí Tính Toán (NVIDIA Tesla T4)
- **Tính bổ trợ không gian của 3 phân hệ:**
  - **Thân chai:** Bao quát $16\text{ cm}$ cột chất lỏng, bắt dị vật lơ lửng/bám thành, nhưng bị che khuất vùng đáy $14\%$ và vùng ngấn nước $4\%$.
  - **Đáy chai:** Chuyên trị vùng đáy $14\%$ nơi dị vật nặng lắng đọng, nhưng dễ bị lóa gân *petaloid* và khó thấy màng nhựa siêu mỏng trong suốt.
  - **Mặt nước:** Chuyên trị vùng ngấn nước $4\%$ nơi dị vật nhẹ nổi (giấy, băng keo, chỉ, thủy tinh), nhưng nhạy cảm với bọt khí và dao động mặt thoáng.
- **Độ trễ suy luận riêng lẻ từng mô hình trên NVIDIA Tesla T4:**
  - **Thân chai ($512 \times 256$):** `PaDiM` **$14{,}80\text{ ms}$** ($67{,}5\text{ FPS}$, $3{,}6\text{ GFLOPs}$) | `EfficientAD` $17{,}11\text{ ms}$ ($58{,}4\text{ FPS}$) | `RD` $19{,}00\text{ ms}$ ($52{,}6\text{ FPS}$) | `PatchCore` $20{,}31\text{ ms}$ ($49{,}2\text{ FPS}$).
  - **Mặt nước:** `YOLOv8n-seg` **$28{,}2\text{ ms}$** ($11{,}5\text{ GFLOPs}$) + `PatchCore` từ **$20{,}9\text{ ms}$** (Coreset $1\%$, $12{,}40\text{ MB}$) đến **$55{,}0\text{ ms}$** (Coreset $10\%$) hoặc **$81{,}3\text{ ms}$** (Coreset $20\%$).
  - **Đáy chai:** `YOLOv8n-seg` huấn luyện $66{,}32\text{ s}$; Memory Bank PatchCore Coreset $1\%$ chỉ **$13{,}78\text{ MB}$** (chưa đo độ trễ suy luận riêng đầy đủ).
  - *Lưu ý:* Độ trễ trên chưa bao gồm chi phí đọc video, tracking, chuẩn hóa ROI và tổng hợp quyết định toàn luồng.

---

### Slide 14: Đề Xuất Kết Hợp Quyết Định Ở Cấp Độ Sản Phẩm
- **Tổng hợp cấp chuỗi khung hình cho phân hệ Thân chai** (mỗi lượt chai đi qua vùng quan sát có $N_k \approx 80 - 120$ khung hình):
  $$f_{\text{thân}}(C_k) = \begin{cases} 1, & \displaystyle\sum_{i=1}^{N_k} y_{k,i} \ge K \\ 0, & \text{ngược lại} \end{cases}$$
  *(Với $K$ là ngưỡng số khung hình bất thường tối thiểu cần hiệu chỉnh thực nghiệm ở cấp sản phẩm; giúp khắc phục hiện tượng FN cục bộ do dị vật xoay vào góc khuất).*
- **Quyết định tổng thể sản phẩm $C_k$ theo phép tuyển logic (OR):**
  $$f(C_k) = f_{\text{thân}}(C_k) \lor f_{\text{đáy}}(C_k) \lor f_{\text{mặt}}(C_k)$$
  - Sản phẩm bị loại nếu **ít nhất một** phân hệ phát hiện dị vật.
  - **Thách thức tích hợp:** Cần đồng bộ mã định danh chai đa góc nhìn và hiệu chỉnh ngưỡng để tránh cộng dồn báo động giả từ phân hệ Đáy chai (Spec $50\%$) và Mặt nước (Spec $33{,}33\%$).

---

### Slide 15: Giới Hạn Thực Nghiệm & Khả Năng Tái Lập
- **Giới hạn về dữ liệu & điều kiện quan sát:**
  - Thực nghiệm trong môi trường mô phỏng trên 1 loại mẫu chai PET đỏ $330\text{ ml}$; chưa khảo sát biến thiên tốc độ băng chuyền, rung động cơ học, màu sắc chai/chất lỏng khác nhau.
  - Số lượng **mẫu sạch** ở phân hệ Đáy chai ($4$ ảnh) và Mặt nước ($3$ ảnh test) còn ít $\rightarrow$ độ đặc hiệu biến động mạnh theo từng mẫu đơn lẻ.
  - Phân hệ Thân chai dùng cố định $32$ video lỗi qua 5 fold (luân phiên $20$ video sạch).
  - Chưa đánh giá thực nghiệm tích hợp đồng bộ cả 3 phân hệ trên cùng tập sản phẩm.
- **Tính minh bạch & Tái lập:**
  - Phân hệ Thân chai quản lý phân hoạch và metadata bằng mã băm **SHA-256**.
  - Phân hệ Mặt nước đối sánh backbone qua **5 random seeds** độc lập, tách riêng tập Val hiệu chỉnh ngưỡng và Test độc lập.
  - Phân hệ Đáy chai cần bổ sung chi tiết phân hoạch tập dựng Memory Bank và hiệu chỉnh ngưỡng.

---

### Slide 16: Kết Luận & Định Hướng Phát Triển
- **Kết luận chính:**
  - Đã xây dựng hoàn chỉnh quy trình thu nhận, tiền xử lý và đánh giá định lượng độc lập cho **3 phân hệ kiểm định chai nước**: Thân chai (Balanced Acc $82{,}29\%$, AUROC $0{,}8835$, OOF Spec $91{,}67\%$ với Reverse Distillation), Đáy chai (Recall $96{,}30\%$, F1 $94{,}55\%$), Mặt nước (AUROC $98{,}39\%$, Recall $95{,}24\%$, F1 $93{,}02\%$).
  - Chứng minh ưu thế vượt trội của các mô hình phát hiện bất thường học sâu bán giám sát so với thị giác máy tính cổ điển và tính khả thi về mặt độ trễ/bộ nhớ (Coreset $1\% - 5\%$, PaDiM $67{,}5\text{ FPS}$).
- **6 hướng phát triển tiếp theo:**
  1. **Mở rộng dữ liệu:** Tăng mạnh mẫu sạch (có bọt khí, dao động ngấn nước) và đa dạng hóa dị vật mảnh/trong suốt/dạng sợi.
  2. **Cải thiện quang học:** Thử nghiệm **kính lọc phân cực tròn (CPL)** và **đèn LED vòng khuếch tán** cho Camera đáy chai.
  3. **Hoàn thiện tổng hợp chuỗi video:** Gắn mã định danh sản phẩm và hiệu chỉnh ngưỡng $K$ cho phân hệ thân chai.
  4. **Đo lường độ trễ toàn luồng (End-to-End):** Đo cả độ trễ suy luận phân hệ đáy chai và chi phí truyền/xử lý ảnh.
  5. **Tích hợp 3 phân hệ:** Đồng bộ đa góc nhìn và kiểm chứng hiệu năng thực tế công thức tuyển logic cấp sản phẩm.
  6. **Thử nghiệm dây chuyền thực:** Đánh giá dưới rung động cơ học, thay đổi tốc độ băng tải và kết nối PLC/cơ cấu gạt loại sản phẩm lỗi.
