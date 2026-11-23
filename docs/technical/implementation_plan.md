# KẾ HOẠCH TRIỂN KHAI: DETECT DỊ VẬT TRONG CHAI NƯỚC

**Đội ngũ thực hiện:** antigravity
**Mục tiêu cốt lõi:** Phát hiện và định vị vùng chứa dị vật (sợi chỉ, nhựa, giấy) trong vùng chất lỏng của chai nước đang di chuyển, đồng thời bỏ qua các khuyết điểm vỏ chai (móp, xước). Không cần phân loại dị vật.

---

## GIAI ĐOẠN 0: Chuẩn bị dữ liệu (Dataset Preparation)
*Nhiệm vụ: Xây dựng tập dữ liệu chuẩn để model học được đâu là "chai bình thường".*

*   **Tập Train:** Chỉ bao gồm các hình ảnh chai KHÔNG có dị vật. **Bắt buộc** phải đưa vào tập train các mẫu chai có khuyết điểm được cho phép (chai móp nhẹ, xước, bọt khí, thay đổi ánh sáng/phản chiếu) để model học cách bỏ qua chúng.
*   **Tập Test:** Phân chia thành ảnh bình thường (normal) và ảnh có dị vật (anomaly - chứa sợi chỉ, nhựa, giấy). Cần gán nhãn (annotation) vị trí dị vật (dạng tọa độ bounding box: `x1, y1, x2, y2` hoặc mask) trên tập test để phục vụ việc đánh giá localization.

---

## GIAI ĐOẠN 1: Tiền xử lý và Xác định Vùng quan tâm (ROI & Masking)
*Nhiệm vụ: Lấy được chính xác vùng chất lỏng cần phân tích.*

1.  **Cắt vùng chai nước (Bottle ROI):** Kế thừa phương pháp frame subtraction hiện có để lấy tọa độ `x1, y1, x2, y2` và crop ảnh chai nước từ frame gốc.
2.  **Chuẩn hóa tọa độ (Alignment):** Resize các ROI về kích thước cố định (ví dụ: `224x224` hoặc `256x256`) và thực hiện biến đổi hình học (nếu cần) để vùng chất lỏng của các chai nằm ở vị trí đồng nhất.
3.  **Tạo Liquid Mask:** Xây dựng polygon/rectangle mask thủ công để khoanh vùng khu vực chất lỏng. Loại bỏ hoàn toàn vùng nắp (cap), vùng đáy (base) và hai bên thành chai ra khỏi khu vực phân tích.
4.  **Nghiệm thu Giai đoạn 1:** Trực quan hóa (Visualize) bottle ROI và kiểm tra độ chính xác của Liquid Mask trên nhiều mẫu chai khác nhau.

---

## GIAI ĐOẠN 2: Xây dựng Baseline thuần Computer Vision
*Nhiệm vụ: Tạo một baseline đơn giản bằng phép trừ ảnh để làm cơ sở so sánh (Non-Deep Learning).*

1.  **Implement Difference logic:** Tính toán độ lệch tuyệt đối (`cv2.absdiff`) giữa ảnh chai hiện tại (Current Bottle) và một ảnh chai chuẩn (Normal Template).
2.  **Áp dụng Mask & Threshold:** Chỉ giữ lại phần chênh lệch nằm trong Liquid Mask. Chuyển đổi ảnh sang ảnh xám và áp dụng ngưỡng (threshold) để tạo binary map.
3.  **Trực quan hóa:** Hiển thị (visualize) difference map để kiểm tra bài toán có thể giải quyết tốt tới đâu bằng phương pháp đối chiếu pixel thông thường.

---

## GIAI ĐOẠN 3: Tích hợp Model Anomaly Detection (Deep Learning)
*Nhiệm vụ: Áp dụng model học sâu để trích xuất đặc trưng bất thường.*

1.  **Thiết lập Model:** Ưu tiên triển khai nghiệm thử các model như **PatchCore** hoặc **PaDiM**.
2.  **Huấn luyện:** Truyền input đầu vào là Liquid ROI của tập train (chỉ gồm chai bình thường) để model học các đặc trưng chuẩn.
3.  **Kiểm thử Output:** Lấy output từ model trên tập test, yêu cầu trích xuất được 2 thông tin: 
    *   `anomaly_score` (điểm bất thường của cả ảnh).
    *   `anomaly_map` (bản đồ nhiệt/bản đồ bất thường của các pixel).
4.  **Môi trường thực nghiệm trực tuyến (Kaggle Notebooks):**
    *   🧪 [Kiểm định đáy chai (Bottle Bottom YOLO + PatchCore)](https://www.kaggle.com/code/dangthtai/bottle-bottom-inspection-yolo-patchcore/notebook)
    *   🌊 [Kiểm định mặt nước & ngấn nước (Water Surface)](https://www.kaggle.com/code/dangthtai/notebooka60a0ab9d7)
    *   📖 Chi tiết cấu hình xem tại: [kaggle_notebooks.md](file:///D:/PARA%20Method/Project/NCKH/docs/technical/kaggle_notebooks.md)

---

## GIAI ĐOẠN 4: Định vị dị vật (Localization)
*Nhiệm vụ: Chuyển đổi Anomaly map thành Bounding Box cụ thể.*

1.  **Nhị phân hóa:** Áp dụng ngưỡng (threshold) lên `anomaly_map` để tạo binary anomaly map.
2.  **Lọc nhiễu & Xác định vị trí:**
    *   Sử dụng các phép toán hình thái học (Morphological opening/closing) để làm sạch nhiễu.
    *   Tìm các thành phần liên thông (Connected Components/Contours).
    *   Loại bỏ các vùng có diện tích quá nhỏ (`component_area < MIN_AREA`) và các vùng nằm ngoài Liquid Mask.
3.  **Xuất kết quả:** Đóng khung Bounding Box (`x1, y1, x2, y2`) cho các vùng hợp lệ còn lại.

---

## GIAI ĐOẠN 5: Xử lý chuỗi thời gian & Loại bỏ False Positive
*Nhiệm vụ: Đảm bảo độ tin cậy khi chai di chuyển trên băng chuyền (Temporal Consistency).*

1.  **Theo dõi liên khung hình (Temporal Tracking):** Liên kết các anomaly detected giữa các frame liên tiếp nhau dựa trên chỉ số IoU của bounding box.
2.  **Quyết định cuối cùng:** Chỉ kết luận là "Có dị vật" nếu vùng bất thường xuất hiện liên tục trong `>= N` frame liên tiếp. Nếu chỉ xuất hiện ở 1 frame, đánh giá đó là nhiễu/phản chiếu ánh sáng và bỏ qua.
3.  **Stress Test:** Đặc biệt kiểm tra lại (đánh giá false positive) hệ thống với các trường hợp vỏ chai bị móp, xước, có bọt khí hoặc gợn chất lỏng để đảm bảo chúng trả về kết quả "Normal".

---

## KẾT QUẢ NGHIỆM THU (Deliverables)

Hệ thống cần trả về một object JSON có cấu trúc như sau ở output cuối cùng của mỗi chai:

```json
{
    "is_foreign_object": true,
    "confidence": 0.91,
    "bbox": [120, 150, 145, 180]
}
```
*(Lưu ý: Không cần key "class" phân loại dị vật).*

### Các Metric cần đánh giá:

*   **Image-level:** Precision, Recall, F1-score, FPR (False Positive Rate), FNR (False Negative Rate - *đặc biệt chú ý để không lọt dị vật*).
*   **Localization:** IoU, Detection Recall, Localization accuracy.
*   **Production:** FPS, Latency cho mỗi chai (thời gian xử lý).