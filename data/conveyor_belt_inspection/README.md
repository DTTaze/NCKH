# 📦 Conveyor Belt Inspection Dataset (Hệ Thống 3 Camera & Chai Sting Đỏ)
### *Tập dữ liệu thực nghiệm kiểm định dị vật và phân tích động học đa góc nhìn*

---

## 📌 1. Tổng quan Tập dữ liệu
Tập dữ liệu phục vụ nghiên cứu kiểm định chất lượng đóng chai tự động trên băng chuyền với thiết lập **3 góc camera đồng bộ** trên đối tượng **Chai nước Sting dâu đỏ**:
1. 📷 **Camera Góc 1: Từ trên xuống (Top-down View)** — Chiếu thẳng đứng từ trên xuống đáy chai để quan sát cặn lắng, mảnh dị vật chìm dưới đáy và phân biệt bọt khí tự nhiên trong nước ngọt.
2. 📷 **Camera Góc 2: Chụp xiên qua mặt nước tại miệng chai (Angled View through Water Surface)** — Góc nghiêng hướng qua ngấn nước và miệng chai để phát hiện dị vật nổi (mảnh giấy, vải vụn trôi dạt) và phân đoạn mặt thoáng bằng YOLOv8-seg.
3. 📷 **Camera Góc 3: Quay chai di chuyển trên băng chuyền (Horizontal / Tracking View)** — Góc nhìn ngang trực diện bắt trọn chu kỳ di chuyển của chai trên băng tải, đo đạc quang lưu và bám vết dị vật bị kéo chuyển động.

- **Đối tượng thử nghiệm:** Chai nước ngọt **Sting dâu màu đỏ** (môi trường chất lỏng có màu, đặt ra thách thức quang học hấp thụ và tán xạ).
- **Dị vật thực nghiệm:** **Mảnh giấy, mảnh vải vụn**, sợi chỉ, băng dính bề mặt, mảnh thủy tinh và bọt khí động học.

---

## 📁 2. Cấu trúc Thư mục Chuẩn hóa (Directory Structure)

```text
data/conveyor_belt_inspection/
├── horizontal_view/            # 📷 Góc 3: Quay ngang chai di chuyển trên băng chuyền
│   ├── glass/                  # 6 video .MOV (dị vật mảnh chìm/chuyển động)
│   └── tape_surface/           # 5 video .MOV (dị vật bám ngoài vỏ chai)
│
├── top_down_view/              # 📷 Góc 1: Góc nhìn từ trên xuống (Đáy chai & bọt khí)
│   ├── bubble/                 # 16 ảnh .jpg chuẩn hóa RGB 95 (bọt khí tự nhiên trong nước ngọt)
│   ├── glass/                  # 8 ảnh .jpg chuẩn hóa RGB 95 (dị vật chìm góc đáy chai)
│   └── shake/                  # 1 video .MOV (thực nghiệm lắc chai quay từ trên xuống)
│
├── angled_view/                # 📷 Góc 2: Chụp xiên qua mặt nước tại miệng chai
│   ├── increase_angle/         # 8 ảnh .jpg chuẩn hóa RGB 95 (thực nghiệm thay đổi góc nghiêng)
│   ├── normal/                 # Chai Sting đỏ đạt chuẩn (Normal)
│   │   ├── static/             # 15 ảnh .jpg chuẩn hóa RGB 95 (chai đứng yên)
│   │   └── shake/              # 1 video .MOV (chai lắc trên băng chuyền)
│   ├── paper/                  # 8 ảnh .jpg chuẩn hóa RGB 95 (dị vật mảnh giấy)
│   ├── tape/                   # 12 ảnh .jpg chuẩn hóa RGB 95 (dị vật băng dính)
│   └── thread/                 # 6 ảnh .jpg chuẩn hóa RGB 95 (dị vật sợi chỉ/vải)
│
├── water_surface_segmentation/ # Phân đoạn đa giác mặt nước & ngấn nước COCO (10 ảnh chuẩn RGB + _annotations.coco.json)
├── metadata.csv                # Bảng tra cứu (Manifest) 86 tệp với độ phân giải, FPS, thời lượng
└── README.md                   # Tài liệu đặc tả kỹ thuật tập dữ liệu
```

*(Lưu ý: Toàn bộ 73 ảnh gốc `.HEIC` ban đầu chụp từ iPhone đã được di chuyển lưu trữ an toàn tại [`data/archive_heic`](file:///D:/PARA%20Method/Project/NCKH/data/archive_heic) để đảm bảo toàn bộ thư mục dữ liệu làm việc đều là `.jpg` RGB 95 chuẩn hóa).*

---

## 🔬 3. Thống kê Kỹ thuật Chi tiết (Data Specifications)

- **Tổng số tệp gốc:** 86 tệp (gồm **13 video 4K** và **73 ảnh độ phân giải cao**).
- **Chuẩn hóa định dạng ảnh:**
  - Toàn bộ **73 ảnh `.HEIC`** gốc (chụp từ iPhone) đã được xuất thêm bản **JPEG chuẩn RGB (`.jpg`, Quality 95)** cùng tên, tương thích ngay lập tức với `cv2.imread()`, `PIL.Image.open()`, `torchvision`, `ultralytics YOLO`.
  - Không làm mất mát thông tin EXIF / hướng xoay gốc (Orientation Preserved).
- **Thông số Video:**
  - Độ phân giải: **$3840 \times 2160$** (4K UHD) và **$2160 \times 3840$** (Vertical 4K).
  - Tốc độ khung hình (Frame Rate): **~59.94 FPS** (Slow-motion capture chuẩn công nghiệp).
  - Định dạng: `.MOV` (Apple ProRes / H.264).
- **Bảng phân loại chi tiết:**

| Góc nhìn (Viewpoint) | Thể loại | Số lượng | Định dạng | Ý nghĩa thực nghiệm |
| :--- | :--- | :---: | :--- | :--- |
| **Horizontal (Ngang)** | `glass` | 6 videos | `.MOV` (4K 60fps) | Bám vết mảnh thủy tinh chìm dưới đáy chai khi di chuyển |
| | `tape_surface` | 5 videos | `.MOV` (4K 60fps) | Phân biệt lỗi bám ngoài vỏ chai vs. dị vật lơ lửng bên trong |
| **Top-down (Trên xuống)**| `bubble` | 16 photos | `.jpg` (RGB 95) | Mẫu đạt chuẩn có bọt khí (phân biệt bọt khí vs. dị vật) |
| | `glass` | 8 photos | `.jpg` (RGB 95) | Bổ sung dị vật thủy tinh góc đáy chai (trước đây chưa có) |
| | `shake` | 1 video | `.MOV` (4K 60fps) | Quan sát xoáy nước và lắng cặn từ góc trên xuống |
| **Angled (Xéo 45°)** | `normal/static` | 15 photos | `.jpg` (RGB 95) | Mẫu chai chuẩn tĩnh ở góc nghiêng |
| | `normal/shake` | 1 video | `.MOV` (4K 60fps) | Động học bọt khí khi lắc chai không có dị vật |
| | `paper` | 8 photos | `.jpg` (RGB 95) | Mảnh giấy phản xạ ánh sáng góc nghiêng |
| | `tape` | 12 photos | `.jpg` (RGB 95) | Băng dính dưới góc chiếu sáng xiên |
| | `thread` | 6 photos | `.jpg` (RGB 95) | Sợi chỉ mảnh lơ lửng dưới góc nghiêng |
| | `increase_angle` | 8 photos | `.jpg` (RGB 95) | Khảo sát ngưỡng góc nhìn tới hạn |

---

## 💡 4. Hướng dẫn Sử dụng trong Dự án

### 1. Đọc dữ liệu ảnh chuẩn hóa trong Python:
```python
from pathlib import Path
import cv2

data_dir = Path("data/conveyor_belt_inspection")

# Đọc tất cả ảnh JPG đã chuẩn hóa của dị vật mảnh giấy
paper_images = list((data_dir / "angled_view" / "paper").glob("*.jpg"))
for img_path in paper_images:
    img = cv2.imread(str(img_path))
    print(f"Đọc thành công: {img_path.name}, shape={img.shape}")
```

### 2. Nạp video vào Pipeline kiểm định băng chuyền:
```bash
python -m src.pipelines.conveyor_inspection_pipeline \
  --input data/conveyor_belt_inspection/horizontal_view/glass/IMG_1231.MOV \
  --config configs/conveyor_inspection.yaml
```

### 3. Tra cứu siêu dữ liệu từ `metadata.csv`:
```python
import pandas as pd

df = pd.read_csv("data/conveyor_belt_inspection/metadata.csv")
print(df.groupby(["viewpoint", "category", "media_type"]).size())
```
