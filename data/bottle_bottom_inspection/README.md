# 🍾 NCKH Bottle Bottom Inspection Dataset (Thực nghiệm Đáy chai Sting Đỏ)

Tập dữ liệu phục vụ nghiên cứu và kiểm định chất lượng đáy chai nước giải khát **Sting dâu màu đỏ** trong dây chuyền sản xuất tự động sử dụng **Camera Góc 1 (Nhìn thẳng từ trên xuống)**:
1. **Phân đoạn đa giác đĩa đáy chai (YOLOv8-seg)** nhằm loại bỏ quầng lóa đỏ ngoại biên của chai Sting.
2. **Trích xuất đặc trưng và phát hiện bất thường không giám sát (PatchCore)** với bộ nhớ Coreset (WideResNet-50-2).
3. **Kiểm thử và đánh giá phát hiện dị vật (Normal vs. Foreign Object)**: Mảnh giấy, mảnh vải vụn, sợi chỉ, hạt cặn lắng so với mẫu bọt khí tự nhiên trong dung dịch nước ngọt có màu.

---

## 📁 Cấu trúc Thư mục (Directory Structure)

```text
bottle_bottom_inspection/
├── yolo_segmentation/                    # Dữ liệu phân đoạn đĩa đáy chai (Roboflow COCO)
│   ├── _annotations.coco.json            # Tọa độ polygon nhãn đĩa đáy chai (đã đồng bộ tên mới)
│   └── yolo_seg_001.jpg -> yolo_seg_015.jpg # 15 ảnh mẫu dùng huấn luyện YOLOv8-seg
│
└── dataset/                              # Tập dữ liệu hợp nhất (Chuẩn kiểm định Binary + Chi tiết nhãn)
    ├── normal/                           # Đáy chai bình thường / đạt chuẩn
    │   ├── clean/                        # Đáy chai sạch không lỗi (2 ảnh từ conveyor & top-down)
    │   └── normal_bubles/                # Đáy chai bình thường có bọt khí (16 ảnh)
    └── foreign_object/                   # Đáy chai có dị vật bất thường
        ├── Bao/                          # Dị vật thực nghiệm Bảo (25 ảnh)
        ├── Kien/                         # Dị vật thực nghiệm Kiên (19 ảnh)
        ├── paper/                        # Dị vật mảnh giấy (2 ảnh)
        ├── plastic_piece/                # Dị vật mảnh nhựa (2 ảnh)
        ├── same_color_plastic_piece/     # Dị vật nhựa đồng màu (1 ảnh)
        ├── thread/                       # Dị vật sợi chỉ (2 ảnh)
        └── thread_and_paper/             # Dị vật sợi & giấy (2 ảnh)
```

---

## 🔬 Thông số Kỹ thuật
- **Tổng số tệp ảnh:** 86 ảnh + 1 file nhãn COCO JSON (71 ảnh trong `dataset/` + 15 ảnh trong `yolo_segmentation/`).
- **Quy chuẩn đặt tên:**
  - `yolo_segmentation/`: `yolo_seg_001.jpg` đến `yolo_seg_015.jpg` (đã đồng bộ vào `_annotations.coco.json`).
  - `dataset/`: Tiền tố theo subfolder + số thứ tự 3 chữ số (`clean_001.jpg`, `bubble_001.jpg`, `bao_001.jpg`, `kien_001.jpg`, v.v.).
- **Định dạng:** 100% JPEG chuẩn RGB trên toàn bộ dataset (chất lượng 98, tương thích trực tiếp mọi thư viện AI/CV).
- **Mục tiêu sử dụng:** Kaggle Dataset, YOLOv8-seg, PatchCore Anomaly Detection.
