# 🌀 Dataset 2: Thực nghiệm Chai Đứng yên Xoáy Nước (Stationary Swirl / Fluid Rotation)

Tập dữ liệu video quay hiện tượng động học chất lỏng trong chai nước: Chai được kích thích xoay tròn chất lỏng rồi dừng đột ngột để dị vật xoáy theo dòng chảy quán tính, giúp tách biệt dị vật khỏi nền vỏ chai tĩnh.

---

## 🏗️ Cấu trúc Thư mục

```text
data/stationary_swirl/
├── raw/                              # 34 Videos thực nghiệm gốc (.MOV)
│   ├── normal/                       # 11 videos (clean_backlight, clean_reflection, shadow_bubble)
│   ├── anomaly/                  # 23 videos (single_paper, single_plastic, multi_*, ...)
│   ├── metadata.csv              # Bảng định lượng điều kiện quay, ánh sáng, dị vật
│   └── README.md                 # Đặc tả chi tiết từng kịch bản video
│
├── annotations/                      # Cấu hình định vị thân chai
│   └── crop_regions/             # File crop_regions.json cho 8 kịch bản quay
│
└── splits/                       # Phân chia dữ liệu Machine Learning (No-leakage split)
    ├── train/                    # 5 videos normal
    ├── val/                      # 3 normal + 9 abnormal
    ├── test/                     # 3 normal + 14 abnormal
    └── split_metadata.csv        # Bảng metadata chỉ định phân chia train/val/test
```

---

## 🔬 Đặc điểm Kỹ thuật
- **Định dạng video:** QuickTime `.MOV`, H.264 / HEVC, 1920x1080 @ 30 FPS.
- **Phương pháp gán nhãn:** Tọa độ Bounding Box `crop_regions.json` định vị vùng chứa chất lỏng của thân chai, loại bỏ rung chấn cơ học và nền ngoại cảnh.
- **Mục tiêu mô hình:**
  1. Trích xuất quang lưu Farneback / Dense Optical Flow.
  2. Bám vết động học Centroid Tracking (quỹ đạo $(x_t, y_t)$, vận tốc $v$, gia tốc $a$).
  3. Video Anomaly Detection (VAD) phân biệt chuyển động dị vật với bọt khí hoặc bóng vỏ chai.
