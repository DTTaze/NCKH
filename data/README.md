# 🗂️ Quản lý Dữ liệu Thực nghiệm NCKH (Datasets Repository)

Thư mục `data/` được quy hoạch gọn gàng, rõ ràng phục vụ thiết lập **3 góc camera thu nhận hình ảnh** trên đối tượng **Chai nước Sting đỏ** của đề tài NCKH 2026:
- **Đối tượng thử nghiệm:** Chai nước giải khát **Sting dâu màu đỏ** (màu đỏ trong suốt/bán trong suốt, nền màu ảnh hưởng đến độ tương phản của quang lưu và phân đoạn).
- **Loại dị vật thực nghiệm:** Mảnh giấy (paper), mảnh vải vụn (fabric), sợi chỉ, băng dính và bọt khí động học.
- **Thiết lập 3 góc camera đồng bộ:**
  1. 📷 **Góc từ trên xuống (Top-down View):** Kiểm định cặn đáy, dị vật chìm dưới đáy chai Sting.
  2. 📷 **Góc chụp xiên qua mặt nước tại miệng chai (Angled View):** Kiểm định dị vật nổi, rác bám viền ngấn nước (water surface) tại miệng chai.
  3. 📷 **Góc quay chai di chuyển trên băng chuyền (Horizontal / Tracking View):** Bám vết thân chai khi di chuyển và phân tích động học dị vật chuyển động.

---

## 📁 1. Cấu trúc Thư mục Chuẩn hóa

```text
data/
├── bottle_bottom_inspection/         # 🍾 Góc 1: Kiểm định đáy chai (Top-down view)
│   ├── dataset/                      # Ảnh phân loại nhị phân (normal/ vs foreign_object/)
│   │   ├── normal/                   # Mẫu đạt chuẩn (clean, normal_bubbles)
│   │   └── foreign_object/           # Mẫu có dị vật (giấy, vải, sợi, nhựa,...)
│   ├── yolo_segmentation/            # 15 ảnh gán nhãn COCO polygon phân đoạn đĩa đáy chai
│   └── README.md                     # Tài liệu đặc tả tập dữ liệu đáy chai
│
├── conveyor_belt_inspection/         # 🚀 Góc 2 & 3: Kiểm định trên băng chuyền di chuyển
│   ├── horizontal_view/              # Góc 3: Quay ngang thân chai di chuyển trên băng chuyền (.MOV 4K 60fps)
│   ├── top_down_view/                # Góc 1: Góc nhìn từ trên xuống đáy chai (.jpg RGB 95, .MOV)
│   ├── angled_view/                  # Góc 2: Góc nhìn xiên qua mặt nước & miệng chai (.jpg RGB 95, .MOV)
│   ├── water_surface_segmentation/   # Phân đoạn đa giác mặt nước & ngấn nước miệng chai (COCO JSON + JPG)
│   ├── metadata.csv                  # Bảng siêu dữ liệu (Manifest) các tệp thực nghiệm
│   └── README.md                     # Tài liệu đặc tả tập dữ liệu băng chuyền
│
├── archive_heic/                     # 📦 Lưu trữ toàn bộ 73 ảnh gốc .HEIC từ iPhone (117 MB)
├── external/                         # 🌐 6 dataset công khai từ Kaggle (MVTec Bottle, Liquid Level, Bottle Defects,...)
└── README.md                         # Hướng dẫn tổng quan quản lý dữ liệu
```

---

## 📌 2. Bảng Tóm tắt Các Tập Dữ liệu Chính

| Tập Dữ liệu | Đường dẫn | Đối tượng & Phạm vi | Góc Camera | Định dạng |
| :--- | :--- | :--- | :---: | :--- |
| **Kiểm định Đáy chai** | [`data/bottle_bottom_inspection/`](file:///D:/PARA%20Method/Project/NCKH/data/bottle_bottom_inspection) | Đáy chai Sting đỏ, phân đoạn đĩa đáy, phát hiện dị vật chìm (giấy, vải, cặn) | Góc 1 (Trên xuống) | `.jpg` RGB 98, COCO JSON |
| **Kiểm định Mặt nước** | [`data/conveyor_belt_inspection/water_surface_segmentation/`](file:///D:/PARA%20Method/Project/NCKH/data/conveyor_belt_inspection/water_surface_segmentation) | Phân đoạn đa giác ngấn nước và phát hiện dị vật nổi tại miệng chai | Góc 2 (Xiên miệng chai) | `.jpg` RGB 95, COCO JSON |
| **Kiểm định Băng chuyền** | [`data/conveyor_belt_inspection/`](file:///D:/PARA%20Method/Project/NCKH/data/conveyor_belt_inspection) | Bám vết thân chai di chuyển, phân tích quang lưu Farneback, dị vật kéo trên băng tải | Góc 2 (Xiên) & Góc 3 (Ngang) | `.MOV` 4K 60fps, `.jpg` RGB 95 |
| **Dữ liệu Kaggle Mở rộng** | [`data/external/`](file:///D:/PARA%20Method/Project/NCKH/data/external/README.md) | 6 dataset công khai từ Kaggle (MVTec AD Bottle, Liquid Level, Industrial Bottle, Bottle Defects) | Đa góc nhìn & Benchmark | `.jpg`, `.png`, YOLO/VOC/LabelMe |

---

> [!TIP]
> - Toàn bộ ảnh thực nghiệm trong [`conveyor_belt_inspection`](file:///D:/PARA%20Method/Project/NCKH/data/conveyor_belt_inspection) đã được chuẩn hóa sang định dạng `.jpg` RGB (chất lượng 95), tương thích trực tiếp với `cv2.imread()`, `torchvision`, `ultralytics YOLO`.
> - Ảnh gốc định dạng `.HEIC` (chụp từ iPhone) đã được chuyển vào lưu trữ an toàn tại [`data/archive_heic`](file:///D:/PARA%20Method/Project/NCKH/data/archive_heic).
> - Để tra cứu chi tiết độ phân giải, FPS, số frame và thời lượng của từng video/ảnh, mở tệp [`conveyor_belt_inspection/metadata.csv`](file:///D:/PARA%20Method/Project/NCKH/data/conveyor_belt_inspection/metadata.csv).
