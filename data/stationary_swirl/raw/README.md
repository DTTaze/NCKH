# 📹 Đặc tả Dữ liệu Video Thô (Raw Video Dataset Specification)

Tài liệu mô tả chi tiết các kịch bản thực nghiệm, thông số kỹ thuật và cấu trúc thư mục của tập dữ liệu video phục vụ đề tài NCKH: **Nhận diện & Phân tích Động học Dị vật trong Chai Nước**.

> [!NOTE]
> Để nạp dữ liệu tự động vào mã nguồn huấn luyện (PyTorch DataLoader / Pandas), vui lòng sử dụng file [`metadata.csv`](metadata.csv) nằm cùng thư mục hoặc [`data/annotations/raw_video_metadata.csv`](../annotations/raw_video_metadata.csv).

---

## 📊 Tổng quan Tập Dữ liệu (Dataset Summary)

- **Tổng số video hiện có:** 34 videos
- **Tổng dung lượng:** ~4.1 GB
- **Định dạng file:** QuickTime Movie (`.MOV`), H.264 / HEVC
- **Phân loại nhị phân chính:**
  - 🟢 **Normal (Bình thường / Không dị vật):** 11 videos (32.4%)
  - 🔴 **Anomaly (Bất thường / Có dị vật):** 23 videos (67.6%)

---

## 🏗️ Chi tiết Các Kịch bản Thực nghiệm (Experimental Scenarios)

### 1. Nhóm Bình thường (`normal/` - 11 Videos)

Nhóm dữ liệu phục vụ huấn luyện mô hình học không giám sát (Unsupervised / One-Class Classification) và kiểm thử khả năng chống nhiễu:

| Thư mục con | Số lượng | Dải File | Điều kiện thực nghiệm | Vai trò trong mô hình |
| :--- | :---: | :--- | :--- | :--- |
| [`clean_backlight/`](normal/clean_backlight/) | 5 | `IMG_0728.MOV` – `IMG_0732.MOV` | Chai sạch, chiếu đèn nền ngược sáng (**Backlight**) | Dữ liệu chuẩn (Golden Baseline) |
| [`clean_reflection/`](normal/clean_reflection/) | 3 | `IMG_0733.MOV` – `IMG_0735.MOV` | Chai sạch, có ánh sáng phản chiếu bề mặt vỏ chai | Thử thách khả năng khử lóa sáng |
| [`shadow_bubble/`](normal/shadow_bubble/) | 3 | `IMG_0736.MOV` – `IMG_0738.MOV` | Không có dị vật, chỉ có bóng vỏ chai & bọt khí chuyển động | Đánh giá độ đặc hiệu (tránh False Positive) |

---

### 2. Nhóm Bất thường / Dị vật (`anomaly/` - 23 Videos)

Nhóm dữ liệu phục vụ đánh giá phát hiện dị vật (VAD) và bám vết động học (Optical Flow & Centroid Tracking):

| Thư mục con | Số lượng | Dải File | Thành phần Dị vật | Đặc điểm động học |
| :--- | :---: | :--- | :--- | :--- |
| [`single_paper/`](anomaly/single_paper/) | 5 | `IMG_0740.MOV` – `IMG_0744.MOV` | 1 Mảnh giấy nhỏ | Lơ lửng, chuyển động chìm chậm |
| [`single_plastic/`](anomaly/single_plastic/) | 5 | `IMG_0748.MOV` – `IMG_0757.MOV` | 2 Mảnh nhựa kích thước 3mm và 1mm | Rơi nhanh hơn, độ tương phản mờ |
| [`multi_plastic_nylon_black/`](anomaly/multi_plastic_nylon_black/) | 10 | `IMG_0707.MOV` – `IMG_0720.MOV` | • 2 Mảnh nhựa nhỏ<br>• 1 Sợi nylon trắng<br>• 1 Hạt đen nhỏ hình cầu | Đa dị vật hỗn hợp, nhiều vận tốc khác nhau |
| [`multi_paper_glass_beads/`](anomaly/multi_paper_glass_beads/) | 3 | `IMG_0723.MOV` – `IMG_0725.MOV` | • 2 Miếng giấy<br>• 1 Miếng thủy tinh trong suốt<br>• 2 Hạt nhỏ tròn | Đa vật liệu (thủy tinh gây khó do khúc xạ) |
| `fiber_objects/` | *0 (Đang cập nhật)* | *Chờ bổ sung* | Dị vật dạng sợi tóc / chỉ | *Dự kiến bổ sung 5 video đợt tới* |

---

## 💻 Cách Tải Dữ liệu vào Code (Usage Guide)

```python
import pandas as pd
from pathlib import Path

# Đọc file metadata chuẩn hóa
metadata_path = Path("data/raw/video/metadata.csv")
df = pd.read_csv(metadata_path)

# 1. Lọc toàn bộ video bình thường để train One-Class Model
normal_videos = df[df["label"] == "normal"]["relative_path"].tolist()

# 2. Lọc video dị vật đơn lẻ để phân tích quỹ đạo động học (Tracking)
single_obj_videos = df[df["case_id"].isin(["case_5_1", "case_5_2"])]["relative_path"].tolist()

print(f"Số lượng video Normal: {len(normal_videos)}")
print(f"Số lượng video Anomaly: {len(df[df['label'] == 'anomaly'])}")
```
