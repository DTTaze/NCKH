# Script Thuyết Trình NCKH: Phân Hệ Đáy Chai & Mặt Nước

> **Khớp theo bộ slide:** [Bao_cao_NCKH_v4.pptx](file:///D:/PARA%20Method/Project/NCKH/docs/reports/03_final/Bao_cao_NCKH_v4.pptx) (Slide 21 → Slide 39)  
> **Thời lượng dự kiến:** ~5 – 6 phút

---

## PHẦN 1: PHÂN HỆ ĐÁY CHAI (Slide 21 → Slide 29) *(~2 phút 45 giây)*

### Slide 21 — Divider 02: Phân hệ Đáy chai *(~5s)*
> "Tiếp nối phần Thân chai, em xin trình bày hai phân hệ bổ trợ còn lại là **Đáy chai** và **Mặt nước**, vốn là hai vùng mà góc nhìn ngang thường bị che khuất. Đầu tiên là **phân hệ Đáy chai**."

### Slide 22 (`21 / 40`) — Thiết lập Camera 1 (90°), Dữ liệu & Ảnh ví dụ Đáy chai *(~25s)*
> "Vùng đáy chai là nơi lắng đọng các dị vật nặng như mảnh thủy tinh, cặn đen, giấy hay sợi chỉ trên 5 múi gân *petaloid*. Thay vì đặt camera dưới gầm băng tải dễ bị che chắn cơ học và bám bẩn, nhóm bố trí **Camera 1** ở độ cao **$25\text{ cm}$**, nhìn **thẳng đứng $90^\circ$ từ miệng chai** xuyên qua **$16\text{ cm}$** cột chất lỏng đỏ (Zoom $1\times$, $26\text{ mm}$). Bộ dữ liệu gồm **$31$ ảnh tĩnh 4K** ($4$ ảnh sạch và $27$ ảnh dị vật), như các ảnh ví dụ thực tế ở bên dưới."

### Slide 23 (`22 / 40`) — Vì sao xuất hiện quầng đỏ xung quanh đáy chai? *(~20s)*
> *(Chỉ vào vùng đỏ ngoài trên hình minh họa)* "Khi chụp từ miệng chai nhìn xuống, trên ảnh xuất hiện một **quầng đỏ rực bao quanh đĩa đáy**. Hiện tượng này do hiệu ứng phối cảnh từ miệng chai hẹp kết hợp với sự hấp thụ và khúc xạ ánh sáng qua dung dịch Sting đỏ và thành trụ PET. Vì vậy, `YOLOv8-seg` được dùng để khoanh chính xác đường viền đĩa đáy (màu tím), cô lập lòng đĩa đáy trước khi đưa vào PatchCore."

### Slide 24 (`22b / 40`) — Tăng cường dữ liệu Đáy chai (Data Augmentation) *(~20s)*
> "Do chai nước tròn xoay tự do trên băng chuyền, nhóm áp dụng **tăng cường dữ liệu mạnh (`StrongBottleAugmentation`)** để tạo tính bất biến góc quay: xoay ngẫu nhiên **$0^\circ\text{–}360^\circ$**, lật ngang/dọc ($p = 0{,}5$), biến đổi Affine nhẹ (dịch $\pm 3\%$, co giãn $0{,}96\text{–}1{,}04$), kết hợp `ColorJitter` ($\pm 18\%$ sáng/tương phản) và làm mờ Gaussian nhẹ. Ảnh bên phải minh họa $12$ mẫu tăng cường sau khi đã loại bỏ quầng đỏ."

### Slide 25 (`22c / 40`) — Tiền xử lý & Cắt lọc vùng Đáy chai (`YOLOv8n-seg`) *(~20s)*
> "Về bước tiền xử lý cắt lọc ROI: `YOLOv8n-seg` dự đoán mask đa giác bao trọn $5$ múi *petaloid*, sau đó áp dụng mặt nạ nhị phân (`bitwise_and`) để **triệt tiêu $100\%$ quầng đỏ ngoại biên**, cắt bounding box vuông và chuẩn hóa về **$512 \times 512\text{ px}$** như hình minh họa từ ảnh gốc đến ảnh sau cắt ở bên dưới."

### Slide 26 (`23 / 40`) — Quy trình huấn luyện & dự đoán Đáy chai *(~20s)*
> "Về quy trình huấn luyện: đầu tiên `YOLOv8n-seg` được train $50$ epochs đạt **Mask mAP50 = $0{,}995$**. Tiếp theo, **`PatchCore` chỉ học từ mẫu sạch** qua `WideResNet-50-2` tạo ra $235.200$ vectơ đặc trưng và nén **Coreset $1\%$** còn **$13{,}78\text{ MB}$**. Khi dự đoán ảnh mới, hệ thống so khớp $k$-NN với bộ Coreset này để đưa ra kết luận và bản đồ nhiệt định vị dị vật."

### Slide 27 (`24 / 40`) — Khảo sát Coreset 1%: Giảm bộ nhớ & chi phí xây dựng *(~15s)*
> "Khảo sát $4$ mức nén Coreset ($1\%, 5\%, 10\%, 20\%$) cho thấy mức **$1\%$** giảm bộ nhớ xuống chỉ còn **$13{,}78\text{ MB}$** và rút ngắn thời gian dựng ngân hàng từ $2.635\text{ s}$ xuống **$132\text{ s}$**. Trên tập $31$ ảnh, mức $1\%$ và $20\%$ đều đạt Recall **$96{,}30\%$** và F1 **$94{,}55\%$**; tuy nhiên nhóm cũng lưu ý do cỡ mẫu $31$ ảnh còn nhỏ, kết quả này chưa thể suy rộng cho tập dữ liệu lớn."

### Slide 28 (`25 / 40`) — Kết quả định lượng (31 ảnh), Heatmap & Hướng khắc phục *(~20s)*
> "Trên $31$ mẫu kiểm định, mô hình đạt **Recall $96{,}30\%$** ($26/27$ dị vật), **AUROC $88{,}89\%$** và **F1 $94{,}55\%$**. Trên ảnh Heatmap, vị trí dị vật tại rãnh đáy hiện lên rất rõ. Nhóm ghi nhận **$1$ ca bỏ sót (FN)** là **mảng thủy tinh trong suốt** ít phản xạ ánh sáng, và **$2$ ca báo nhầm (FP)** do lóa sáng cục bộ tại đỉnh gân *petaloid* — hướng khắc phục trực tiếp là bổ sung **kính lọc phân cực CPL** và **đèn LED vòng khuếch tán**."

### Slide 29 (`26 / 40`) — Ma trận nhầm lẫn Đáy chai *(~10s)*
> "Chi tiết trên ma trận nhầm lẫn: trong $27$ ảnh dị vật phát hiện đúng $26$ (`TP = 26, FN = 1`), còn trong $4$ ảnh sạch nhận đúng $2$ và báo nhầm $2$ (`TN = 2, FP = 2`, Specificity $50{,}00\%$). Vì chỉ có $4$ mẫu sạch nên mỗi $1$ mẫu đổi dự đoán làm Specificity thay đổi tới $25$ điểm $\%$, cho thấy cần bổ sung thêm mẫu sạch ở giai đoạn tiếp theo."

---

## PHẦN 2: PHÂN HỆ MẶT NƯỚC (Slide 30 → Slide 38) *(~2 phút 45 giây)*

### Slide 30 — Divider 03: Phân hệ Mặt nước *(~5s)*
> "Chuyển sang phân hệ thứ ba là **Phân hệ Mặt nước**."

### Slide 31 (`28 / 40`) — Thiết lập Camera 2 (Nghiêng 30°), Dữ liệu & Ảnh ví dụ Mặt nước *(~25s)*
> "Ngấn nước *meniscus* là nơi tập trung các dị vật nhẹ trôi nổi như giấy vụn, băng keo, sợi chỉ. Để tránh lóa gương trực diện lên mặt thoáng, **Camera 2** được gá **nghiêng $30^\circ$** (cao $30\text{ cm}$, cách tâm $30\text{ cm}$, Zoom $2{,}2\times$, độ phân giải 4K). Bộ dữ liệu gồm **$57$ ảnh gốc** tuân thủ kỷ luật **Zero-Leakage**: $9$ ảnh sạch gốc tăng cường thành $270$ ảnh train, $24$ ảnh Validation và $24$ ảnh Test độc lập, như các mẫu minh họa bên dưới."

### Slide 32 (`28b / 40`) — Ví dụ gán nhãn ngấn nước (`mat_nuoc`) & Lý do thiết kế Label *(~20s)*
> "Về cách gán nhãn phân đoạn `mat_nuoc`: nhóm chỉ khoanh đa giác ôm sát đúng **ranh giới tiếp xúc ba pha** của mặt thoáng *meniscus*. Lý do là để loại bỏ hoàn toàn phần cổ chai phía trên (vốn có giọt nước đọng, ren nắp, chữ in hạn sử dụng NSX/HSD) và nền trắng bên ngoài, giúp PatchCore tập trung $100\%$ đặc trưng vào mặt nước."

### Slide 33 (`28c / 40`) — Tăng cường dữ liệu Mặt nước (9 ảnh gốc → 270 ảnh) *(~20s)*
> "Từ $9$ ảnh sạch gốc sau khi tách độc lập, nhóm tăng cường gấp $30$ lần lên **$270$ ảnh huấn luyện** với các phép biến đổi bảo toàn vật lý mặt thoáng: xoay góc nhỏ **$\pm 12^\circ$** mô phỏng dao động nghiêng trên băng tải, lật ngang ($p = 0{,}5$), Affine nhẹ (dịch $\pm 4\%$, scale $0{,}95\text{–}1{,}05$), `ColorJitter` và `GaussianBlur` mô phỏng nhấp nháy đèn LED và *motion blur*."

### Slide 34 (`29 / 40`) — Tiền xử lý & Cắt lọc vùng ngấn nước (`YOLOv8n-seg`) *(~15s)*
> "Ở bước tiền xử lý cắt ROI: `YOLOv8n-seg` phân đoạn ngấn nước (đạt **mAP50 = $0{,}9950$**), kết hợp ràng buộc không gian loại trừ nắp và cổ chai, rồi cắt mặt nạ nhị phân và chuẩn hóa về vùng ROI **$1080 \times 300\text{ px}$** như minh họa $3$ bước từ ảnh gốc đến ROI chuẩn hóa ở bên dưới."

### Slide 35 (`30 / 40`) — Quy trình huấn luyện & dự đoán Mặt nước *(~20s)*
> "Từ $270$ ảnh ROI sạch, `WideResNet-50-2` trích xuất $211.680$ vectơ đặc trưng ($1.240\text{ MB}$) và nén thành Coreset $1\%$ ($12{,}4\text{ MB}$) hoặc $5\%$ ($62\text{ MB}$). Khi suy luận trên $24$ ảnh Test độc lập, hệ thống so khớp $k$-NN ($k=3$) để tính điểm bất thường và xuất bản đồ nhiệt."

### Slide 36 (`31 / 40`) — Khảo sát Backbone (5 Seeds) & Tỷ lệ Coreset *(~20s)*
> "Qua đối sánh $5$ random seeds, `WideResNet-50-2` đạt AUROC **$98{,}2\%$**, vượt trội hơn `ResNet-50` ($96{,}4\%$). Khi nén **Coreset $1\%$**, tốc độ suy luận đạt **$47{,}8\text{ FPS}$** ($20{,}9\text{ ms}$), phù hợp dây chuyền tốc độ cao; còn ở mức **Coreset $5\%$**, mô hình giữ **Recall đỉnh $95{,}2\%$** với tốc độ **$28{,}4\text{ FPS}$**."

### Slide 37 (`33 / 40`) — Kết quả Test độc lập (24 ảnh) & Bản đồ nhiệt *(~20s)*
> "Trên tập Test độc lập $24$ ảnh ($3$ sạch + $21$ dị vật), phân hệ Mặt nước đạt **AUROC $98{,}39\%$**, **Recall $95{,}24\%$** ($20/21$), **F1 $93{,}02\%$** và **Precision $90{,}91\%$**. Trên bản đồ nhiệt Heatmap bên phải, các dị vật nổi tại ngấn nước được khoanh vùng chính xác."

### Slide 38 (`34 / 40`) — Kết quả theo nhóm & Giới hạn mẫu sạch *(~20s)*
> "Phân tích chi tiết theo từng nhóm cho thấy mô hình phát hiện **chính xác $100\%$** ở $4$ nhóm: Mảnh thủy tinh ($5/5$), Giấy vụn ($4/4$), Băng keo ($4/4$) và Góc nghiêng ($4/4$). Nhóm chỉ bỏ sót **$1$ sợi chỉ siêu mảnh** dưới $0{,}2\text{ mm}$ ($3/4 = 75{,}0\%$) do tín hiệu bị làm mịn qua phép gom cụm $3\times 3$, và ghi nhận **$2$ báo nhầm (FP)** trong $3$ mẫu sạch do bọt khí vỡ gây gợn sóng mặt nước — cần mở rộng thêm mẫu sạch để đánh giá độ đặc hiệu ổn định hơn."

---

## CHUYỂN TIẾP SANG PHẦN TỔNG KẾT (Slide 39) *(~5s)*

### Slide 39 — Divider 04: Tổng hợp & Kết luận
> "Trên đây là toàn bộ kết quả của hai phân hệ Đáy chai và Mặt nước. Sau đây, em xin chuyển sang phần **Tổng hợp và Kết luận** toàn hệ thống."
