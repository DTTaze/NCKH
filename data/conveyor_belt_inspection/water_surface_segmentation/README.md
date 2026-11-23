# 🌊 Water Surface Segmentation Dataset (Camera Góc 2: Mặt nước & Ngấn nước Chai Sting Đỏ)

Tập dữ liệu gán nhãn phân đoạn đa giác (**Polygon Segmentation**) phục vụ bài toán định vị mặt nước và ngấn nước dao động tại miệng chai **Sting dâu màu đỏ** khi di chuyển trên hệ thống băng chuyền từ **Camera Góc 2 (Chụp xiên qua mặt nước tại miệng chai)**:
1. **Phân đoạn mặt nước (`mat_nuoc`)**: Dò tìm và phân đoạn chính xác đường cong/bề mặt chất lỏng (meniscus) và ngấn nước tại cổ/miệng chai Sting đỏ bằng mô hình YOLOv8-seg.
2. **Khóa vùng chất lỏng hợp lệ (`liquid_valid_mask`)**: Kết hợp cùng mặt nạ thân chai (bottle silhouette) để loại bỏ nhiễu gợn sóng mặt nước phía trên và quầng lóa đỏ, phục vụ phân tích quang lưu (Farneback Optical Flow) và kiểm định dị vật nổi (mảnh giấy, mảnh vải vụn bám mép) không giám sát (PatchCore / PaDiM).
3. **Đánh giá ground truth**: Cung cấp nhãn chuẩn để tính toán sai số định lượng IoU (Intersection over Union) và pixel-level error so với thuật toán dò biên mặt nước tự động.

---

## 📁 1. Cấu trúc Thư mục (Directory Structure)

```text
data/conveyor_belt_inspection/water_surface_segmentation/
├── _annotations.coco.json          # Tệp nhãn COCO chuẩn hóa (category: mat_nuoc, supercategory: Nghi-n-c-u-khoa-h-c)
├── water_surface_001.jpg           # Ảnh 1 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1240.jpg)
├── water_surface_002.jpg           # Ảnh 2 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1240.HEIC -> RGB 95)
├── water_surface_003.jpg           # Ảnh 3 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1241.jpg)
├── water_surface_004.jpg           # Ảnh 4 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1241.HEIC -> RGB 95)
├── water_surface_005.jpg           # Ảnh 5 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1242.jpg)
├── water_surface_006.jpg           # Ảnh 6 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1242.HEIC -> RGB 95)
├── water_surface_007.jpg           # Ảnh 7 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1243.jpg)
├── water_surface_008.jpg           # Ảnh 8 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1243.HEIC -> RGB 95)
├── water_surface_009.jpg           # Ảnh 9 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1244.jpg)
└── water_surface_010.jpg           # Ảnh 10 (Ảnh tĩnh chuẩn góc xéo - Gốc: IMG_1244.HEIC -> RGB 95)
```

---

## 🔬 2. Bảng Ánh xạ Dữ liệu (Dataset Manifest & Mapping)

| Tên chuẩn hóa | Nguồn ảnh gốc trong kho dữ liệu | Kích thước | Định dạng chuẩn | Category ID & Name |
| :--- | :--- | :---: | :---: | :--- |
| `water_surface_001.jpg` | `angled_view/normal/static/IMG_1240.jpg` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_002.jpg` | `angled_view/normal/static/IMG_1240.HEIC` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_003.jpg` | `angled_view/normal/static/IMG_1241.jpg` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_004.jpg` | `angled_view/normal/static/IMG_1241.HEIC` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_005.jpg` | `angled_view/normal/static/IMG_1242.jpg` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_006.jpg` | `angled_view/normal/static/IMG_1242.HEIC` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_007.jpg` | `angled_view/normal/static/IMG_1243.jpg` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_008.jpg` | `angled_view/normal/static/IMG_1243.HEIC` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_009.jpg` | `angled_view/normal/static/IMG_1244.jpg` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |
| `water_surface_010.jpg` | `angled_view/normal/static/IMG_1244.HEIC` | $4032 \times 3024$ | JPEG RGB (Q95) | `id: 1` (`mat_nuoc`) |

---

## 💡 3. Hướng dẫn Sử dụng trong Python

### Đọc dữ liệu ảnh và hiển thị đa giác phân đoạn COCO:
```python
import json
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

data_dir = Path("data/conveyor_belt_inspection/water_surface_segmentation")

# 1. Đọc tệp nhãn COCO
with open(data_dir / "_annotations.coco.json", "r", encoding="utf-8") as f:
    coco = json.load(f)

# 2. Đọc ảnh đầu tiên và vẽ vùng mặt nước
img_info = coco["images"][0]
img_path = data_dir / img_info["file_name"]
img = cv2.imread(str(img_path))

# Tìm annotation tương ứng
ann = next(a for a in coco["annotations"] if a["image_id"] == img_info["id"])
pts = np.array(ann["segmentation"][0], dtype=np.int32).reshape((-1, 1, 2))

# Vẽ polygon mặt nước màu xanh cyan
cv2.polylines(img, [pts], isClosed=True, color=(255, 255, 0), thickness=6)

print(f"Ảnh: {img_info['file_name']}, Kích thước: {img.shape}")
```
