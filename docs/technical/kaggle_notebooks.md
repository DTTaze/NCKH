# 🌐 Danh Mục Kaggle Notebooks Trực Tuyến (Online Research Notebooks)

Tài liệu này tổng hợp các liên kết trực tiếp tới các Jupyter Notebooks đã được cấu hình và chạy thực nghiệm trên nền tảng **Kaggle**, phục vụ đề tài **NCKH 2026: Nhận diện & Phân tích Động học Dị vật trong Chai Nước (Sting Đỏ)**.

---

## 📌 Bảng Tra Cứu Liên Kết Kaggle

| STT | Tên Thực Nghiệm | Liên Kết Trực Tuyến (Kaggle URL) | File Notebook Nội Bộ | Mục Tiêu & Phương Pháp |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **Kiểm định Đáy Chai (Bottle Bottom)** | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/dangthtai/bottle-bottom-inspection-yolo-patchcore/notebook) <br> [bottle-bottom-inspection-yolo-patchcore](https://www.kaggle.com/code/dangthtai/bottle-bottom-inspection-yolo-patchcore/notebook) | [`notebooks/02_bottle_bottom_inspection.ipynb`](file:///D:/PARA%20Method/Project/NCKH/notebooks/02_bottle_bottom_inspection.ipynb) | - Phân đoạn đĩa đáy chai bằng **YOLOv8-seg** loại bỏ quầng lóa ngoại biên.<br>- Trích xuất đặc trưng sâu và phát hiện dị vật chìm (giấy, vải, cặn) bằng **PatchCore (WideResNet-50-2)**.<br>- Khảo sát Coreset Subsampling (1%, 5%, 10%, 20%). |
| **2** | **Kiểm định Mặt Nước & Ngấn Nước (Water Surface)** | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/dangthtai/notebooka60a0ab9d7) <br> [notebooka60a0ab9d7 (Water Surface)](https://www.kaggle.com/code/dangthtai/notebooka60a0ab9d7) | [`notebooks/01_water_surface_inspection.ipynb`](file:///D:/PARA%20Method/Project/NCKH/notebooks/01_water_surface_inspection.ipynb) | - Phân đoạn đa giác ngấn nước (water meniscus) tại cổ/miệng chai Sting đỏ bằng **YOLOv8-seg**.<br>- Phát hiện dị vật nổi và rác bám viền mặt nước bằng **PatchCore Anomaly Detection**. |
| **3** | **Xuất Checkpoint Đáy Chai (Demo Local)** | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/binguynynnhi/notebook836caab881/output?scriptVersionId=373859794) <br> [notebook836caab881 (Output)](https://www.kaggle.com/code/binguynynnhi/notebook836caab881/output?scriptVersionId=373859794) | [`notebooks/kaggle_build_bottom_checkpoints.ipynb`](file:///D:/PARA%20Method/Project/NCKH/notebooks/kaggle_build_bottom_checkpoints.ipynb) | - Build & xuất đủ 2 file trọng số (`bottle_bottom_yolov8n_seg.pt`, `bottle_bottom_patchcore.pt`) với thuật toán cắt mask không lẹm và Mask-Aware PatchCore. |
| **4** | **Xuất Checkpoint Mặt Nước (Demo Local)** | [![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/dangthtai/kaggle-build-water-surface-checkpoints/output?scriptVersionId=373858014) <br> [kaggle-build-water-surface-checkpoints (Output)](https://www.kaggle.com/code/dangthtai/kaggle-build-water-surface-checkpoints/output?scriptVersionId=373858014) | [`notebooks/kaggle_build_water_surface_checkpoints.ipynb`](file:///D:/PARA%20Method/Project/NCKH/notebooks/kaggle_build_water_surface_checkpoints.ipynb) | - Build & xuất đủ 2 file trọng số (`water_surface_yolov8n_seg.pt`, `water_surface_patchcore.pt`) cắt đúng vùng mặt nước (`bitwise_and`) và Mask-Aware PatchCore. |

---

## ⚙️ Hướng Dẫn Cấu Hình Môi Trường Khi Chạy Trên Kaggle

1. **Phần cứng (Accelerator):** Chọn **GPU T4 x2** hoặc **GPU P100**.
2. **Internet:** Bật **Internet ON** ở bảng cấu hình bên phải để tải tự động pre-trained weights (`yolov8n-seg.pt`, `wideresnet50_2`).
3. **Dataset liên kết:**
   - Đảm bảo đã add dataset tương ứng: `dangthtai/bottle-bottom-dataset` (hoặc tập dữ liệu nckh tương đương).
4. **Chạy thực thi:** Chọn **Run All** hoặc chạy tuần tự từng cell để trích xuất biểu đồ ROC/PR và bảng kết quả CSV vào thư mục output `/kaggle/working/`.
