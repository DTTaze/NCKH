# Script Thuyết Trình NCKH: Phân Hệ Đáy Chai & Mặt Nước

> **Khớp theo bộ slide:** [Slide_Bao_cao_NCKH_3_phan_he_v3.pptx](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/docs/reports/03_final/Slide_Bao_cao_NCKH_3_phan_he_v3.pptx) (Slide 11 → Slide 21)  
> **Thời lượng dự kiến:** ~3,5 – 4 phút

---

## PHẦN 1: PHÂN HỆ ĐÁY CHAI (Slide 11 → Slide 15) *(~1 phút 45 giây)*

### Slide 11 — Divider 02: Phân hệ Đáy chai *(~5s)*
> "Tiếp nối phần Thân chai của hai bạn, em xin trình bày hai phân hệ bổ trợ còn lại là **Đáy chai** và **Mặt nước**, vốn là hai vùng mà góc nhìn ngang thường bị che khuất. Đầu tiên là **phân hệ Đáy chai**."

### Slide 12 — Thiết lập Camera 1 & Pipeline *(~25s)*
> "Vùng đáy chai là nơi lắng đọng các dị vật nặng như mảnh thủy tinh, cặn đen hay màng nhựa trên 5 múi gân *petaloid*. Thay vì đặt camera dưới băng tải dễ bị che chắn và bám bẩn, nhóm đặt **Camera 1 nhìn thẳng $90^\circ$ từ miệng chai**, lấy nét sâu xuyên qua **$16\text{ cm}$** chất lỏng đỏ ở độ phân giải 4K. Tập dữ liệu gồm 31 ảnh, kết hợp `YOLOv8n-seg` để tách đĩa đáy và `PatchCore` để phát hiện bất thường."

### Slide 13 — Vì sao xuất hiện quầng đỏ xung quanh đáy chai? *(~25s)*
> *(Chỉ vào vùng đỏ ngoài trên hình minh họa)* "Khi chụp từ miệng chai nhìn xuống, trên ảnh xuất hiện một **quầng đỏ rực bao quanh đĩa đáy**. Hiện tượng này do hai nguyên nhân: thứ nhất là **hiệu ứng phối cảnh** từ miệng chai hẹp nhìn xuống đáy sâu 16 cm; thứ hai là dung dịch Sting đỏ hấp thụ các bước sóng khác và **khúc xạ, phản xạ nhiều lần dọc thành trụ PET**. Nếu đưa nguyên ảnh này vào mô hình sẽ gây nhiễu rất nặng, nên **`YOLOv8n-seg`** đóng vai trò khoanh chính xác đường viền tím đĩa đáy để **cắt bỏ 100% quầng đỏ** bên ngoài."

### Slide 14 — Quy trình huấn luyện & dự đoán Đáy chai *(~25s)*
> "Về quy trình huấn luyện gồm 3 bước: Đầu tiên, `YOLOv8n-seg` được train 50 epochs, đạt **Mask mAP50 là $0{,}995$** để cắt chuẩn ROI $512 \times 512$. Tiếp theo, **`PatchCore` chỉ học từ các ảnh mẫu sạch** qua backbone `WideResNet-50-2` tạo ra hơn 235 nghìn vectơ, rồi nén bằng **Coreset $1\%$** xuống chỉ còn **$13{,}78\text{ MB}$**. Khi dự đoán ảnh mới, hệ thống so khớp láng giềng gần nhất với bộ Coreset này và đối chiếu với ngưỡng $\tau = 2{,}296$."

### Slide 15 — Kết quả Đáy chai, Heatmap & Hướng khắc phục *(~25s)*
> "Trên 31 mẫu kiểm định, mô hình đạt **Recall $96{,}30\%$** ($26/27$ dị vật) và **F1-score $94{,}55\%$**, đồng thời Coreset $1\%$ giữ nguyên hiệu năng tương đương mức $20\%$. Trên ảnh Heatmap, các dị vật tại rãnh đáy hiện lên rất rõ. Nhóm chỉ ghi nhận 1 ca bỏ sót là màng nhựa trong suốt quá mảnh và 2 ca báo giả do lóa đỉnh gân *petaloid* — hướng khắc phục trực tiếp là bổ sung **kính lọc phân cực CPL** và **đèn LED vòng khuếch tán**."

---

## PHẦN 2: PHÂN HỆ MẶT NƯỚC (Slide 16 → Slide 20) *(~1 phút 50 giây)*

### Slide 16 — Divider 03: Phân hệ Mặt nước *(~5s)*
> "Chuyển sang phân hệ thứ ba là **Phân hệ Mặt nước**."

### Slide 17 — Thiết lập Camera 2 & Phân đoạn ngấn nước *(~25s)*
> "Ngấn nước *meniscus* là nơi tập trung các dị vật nhẹ trôi nổi như giấy vụn, băng keo, sợi chỉ. Để tránh lóa gương trực diện, **Camera 2** được gá **nghiêng $30^\circ$** hướng qua miệng chai. Toàn bộ thí nghiệm tuân thủ kỷ luật **Zero-Leakage**: chỉ dùng 9 ảnh sạch gốc tăng cường lên 270 ảnh để train, chọn ngưỡng trên 24 ảnh Validation và kiểm thử độc lập trên 24 ảnh Test. Bước phân đoạn **`YOLOv8n-seg`** đạt **mAP50 $0{,}9950$** chỉ trong **$28{,}2\text{ ms}$**."

### Slide 18 — Quy trình huấn luyện & dự đoán Mặt nước *(~25s)*
> "Tương tự phần đáy chai, `YOLOv8n-seg` cắt gọn vùng ngấn nước kích thước $1080 \times 300$, loại bỏ cổ chai và nền ngoài. Từ 270 ảnh sạch tăng cường, `WideResNet-50-2` trích xuất hơn 211 nghìn vectơ đặc trưng và nén thành Coreset $1\%$ hoặc $5\%$. Khi suy luận trên tập Test độc lập, điểm bất thường được so sánh với **ngưỡng Youden $\tau = 2{,}1704$** đã cố định từ tập Validation."

### Slide 19 — Khảo sát Backbone & Đánh đổi Coreset *(~25s)*
> "Qua đối sánh 5 random seeds, `WideResNet-50-2` đạt AUROC **$98{,}2\%$**, vượt trội hơn `ResNet-50`. Nhìn vào biểu đồ đánh đổi bên phải: khi nén **Coreset $1\%$**, tốc độ suy luận đạt tới **$47{,}8\text{ FPS}$** ($20{,}9\text{ ms}$), phù hợp dây chuyền tốc độ cao; còn ở mức **Coreset $5\%$**, mô hình giữ nguyên **Recall đỉnh $95{,}2\%$** với tốc độ **$28{,}4\text{ FPS}$**."

### Slide 20 — Kết quả Test độc lập & Biểu đồ 5 nhóm dị vật *(~30s)*
> "Trên tập Test độc lập 24 ảnh, phân hệ Mặt nước đạt **AUROC $98{,}39\%$**, **Recall $95{,}24\%$** và **F1 $93{,}02\%$**. Như trên biểu đồ cột, mô hình phát hiện **chính xác $100\%$** ở 4 nhóm: mảnh thủy tinh, giấy vụn, băng keo và góc nghiêng bất thường; chỉ bỏ sót 1 sợi chỉ siêu mảnh dưới $0{,}2\text{ mm}$ và có 2 báo giả do bọt khí vỡ gây gợn sóng mặt nước."

---

## CHUYỂN TIẾP SANG PHẦN TỔNG KẾT (Slide 21) *(~5s)*

### Slide 21 — Divider 04: Tổng hợp & Kết luận
> "Trên đây là toàn bộ kết quả của hai phân hệ Đáy chai và Mặt nước. Sau đây, em xin chuyển sang phần **Tổng hợp và Kết luận** toàn hệ thống."

---

## GHI CHÚ Q&A (Slide 27 — Backup)
- Nếu hội đồng hỏi sâu về **siêu tham số train, số epochs, optimizer, đối sánh 9 ngưỡng cắt hoặc biểu đồ loss**, lật sang **Slide 27 (Backup)** ở cuối bài để trả lời trực tiếp.
