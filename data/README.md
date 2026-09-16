# 📁 Quản lý Dữ liệu Nghiên cứu Khoa học (Scientific Data Management)

Dự án NCKH nghiên cứu 2 phương pháp thu thập dữ liệu thực nghiệm độc lập phục vụ kiểm tra chất lượng nước đóng chai:
1. **`conveyor_belt/`**: Phương pháp chụp ảnh và quay video trên **dây chuyền băng tải chuyển động**.
2. **`stationary_swirl/`**: Phương pháp quay video **chai đứng yên nhưng có xoáy chất lỏng** (Spin-down fluid rotation).

---

## 🏗️ Tổng quan Cấu trúc 2 Bộ Dữ liệu Thực nghiệm

```text
data/
├── conveyor_belt/                    # 🏭 DATASET 1: THỰC NGHIỆM TRÊN DÂY CHUYỀN BĂNG TẢI
│   ├── raw/                          # Ảnh gốc iPhone (.HEIC, .jpg) & Video băng chuyền (.MOV)
│   ├── processed/                    # Ảnh đĩa đáy chai đã crop ROI chuẩn hóa (512x512)
│   ├── annotations/                  # Nhãn COCO segmentation polygon (_annotations.coco.json)
│   └── README.md                     # Đặc tả kỹ thuật tập dữ liệu băng tải
│
└── stationary_swirl/                 # 🌀 DATASET 2: THỰC NGHIỆM CHAI ĐỨNG YÊN XOÁY NƯỚC
    ├── raw/                          # 34 Video quay chất lỏng xoay tĩnh (.MOV) + metadata.csv
    ├── annotations/                  # Cấu hình ROI crop thân chai (crop_regions/ 8 kịch bản)
    ├── splits/                       # Phân chia thử nghiệm ML (train/, val/, test/, split_metadata.csv)
    └── README.md                     # Hướng dẫn chi tiết tập dữ liệu video xoáy
```

> [!NOTE]
> Thư mục `dataset/` ở thư mục gốc của repository là một liên kết tượng trưng (NTFS Directory Junction) trỏ trực tiếp đến `data/stationary_swirl/splits/` để đảm bảo 100% tương thích với các script và Jupyter Notebook hiện hành.

---

## 🔬 So sánh 2 Phương pháp Thu thập Thực nghiệm

| Tiêu chí | 🏭 `conveyor_belt/` (Băng chuyền) | 🌀 `stationary_swirl/` (Chai đứng yên xoáy) |
| :--- | :--- | :--- |
| **Bản chất vật lý** | Đáy chai chuyển động trên băng tải, chiếu sáng trực diện | Chai cố định, nước bên trong xoay quán tính |
| **Định dạng dữ liệu** | Ảnh siêu phân giải `.HEIC`, `.jpg`, Video `.MOV` | 34 Video QuickTime `.MOV` 1080p @ 30 FPS |
| **Phương pháp gán nhãn** | COCO Polygon Segmentation (phân đoạn đĩa đáy chai) | Bounding Box ROI (`crop_regions.json` thân chai) |
| **Bài toán máy học** | Phân loại bất thường ảnh tĩnh (PatchCore + YOLO-seg) | Phân tích động học quang lưu (Optical Flow + Centroid Tracking) |

---

## 💻 Hướng dẫn Sử dụng trong Code (Code Snippets)

### 1. Nạp cấu hình ROI cho Video Xoáy Nước (`stationary_swirl`)
```python
from src.data.crop_loader import find_crop_config_for_video

video_path = "data/stationary_swirl/raw/normal/shadow_bubble/IMG_0736.MOV"
config_path, roi = find_crop_config_for_video(video_path)
print("ROI Thân chai:", roi)
# {'x': 100, 'y': 250, 'width': 360, 'height': 720}
```

### 2. Nạp dữ liệu Phân đoạn Đáy chai Băng Chuyền (`conveyor_belt`)
```python
import json
from pathlib import Path

coco_path = Path("data/conveyor_belt/annotations/_annotations.coco.json")
with open(coco_path, "r", encoding="utf-8") as f:
    coco_data = json.load(f)

print(f"Tổng số ảnh gán nhãn: {len(coco_data['images'])}")
```

### 3. Nạp danh sách Video theo Phân chia Train/Val/Test
```python
import pandas as pd

df = pd.read_csv("data/stationary_swirl/splits/split_metadata.csv")
train_vids = df[df["split"] == "train"]["dataset_path"].tolist()
print(f"Số lượng video tập train: {len(train_vids)}")
```
