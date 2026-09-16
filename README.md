# 🧪 NCKH 2026: Nhận diện & Phân tích Động học Dị vật trong Chai Nước
### *Foreign Object Detection and Spatio-Temporal Motion Analysis in Bottled Water*

---

## 📌 1. Giới thiệu Đề tài Nghiên cứu
Dự án Nghiên cứu Khoa học (NCKH) tập trung giải quyết bài toán kiểm định chất lượng sản phẩm tự động trong dây chuyền sản xuất nước đóng chai bằng **Thị giác Máy tính (Computer Vision)** và **Học sâu (Deep Learning)**:
- **Phát hiện dị vật / vật thể lạ (Foreign Object / Anomaly Detection)** trong môi trường chất lỏng trong suốt.
- **Tách biệt chuyển động của dị vật khỏi nền chai tĩnh** trong điều kiện chai nước đứng yên hoặc di chuyển.
- **Đo đạc động học định lượng**: Tốc độ chuyển động tức thời ($v$), gia tốc ($a$), và quỹ đạo 2D không-thời gian $(x_t, y_t)$ của hạt dị vật.

---

## 🏗️ 2. Cấu trúc Thư mục Chuẩn Nghiên cứu Khoa học

Repository được tổ chức theo tiêu chuẩn dự án nghiên cứu học thuật mô-đun hóa:

```text
NCKH/
├── configs/                     # Cấu hình siêu tham số thí nghiệm (YAML)
│   ├── baseline_config.yaml     # Mô hình baseline ảnh tĩnh 2D (ResNet + k-NN)
│   ├── motion_tracking.yaml     # Cấu hình bám vết quang lưu & trừ nền MOG2
│   └── sota_vad_config.yaml     # Cấu hình Video Anomaly Detection R(2+1)D
│
├── data/                        # Quản lý tập dữ liệu nghiên cứu
│   ├── raw/                     # Dữ liệu ảnh/video gốc (picture/, video/)
│   ├── processed/               # Dữ liệu sau khi crop ROI, trích xuất frames
│   └── annotations/             # Nhãn ground truth phân loại và bám vết
│
├── docs/                        # Tài liệu học thuật đề tài
│   ├── proposal/                # Đề cương thuyết minh đề tài NCKH
│   ├── report/                  # Báo cáo tổng kết đề tài, bài báo khoa học
│   └── presentation/            # Slide thuyết trình bảo vệ trước hội đồng
│
├── experiments/                 # Quản lý kết quả thực nghiệm chuẩn NCKH
│   ├── checkpoints/             # Trọng số mô hình đã huấn luyện (.pth, .onnx)
│   ├── logs/                    # Log huấn luyện & kiểm thử
│   ├── README.md                # Nhật ký thực nghiệm & Bảng đối sánh Paper
│   └── results/                 # Kết quả định lượng & trực quan hóa
│       ├── metrics/             # Bảng số liệu CSV định lượng (Baseline, Kinematics, PatchCore)
│       ├── plots/               # Đồ thị, ma trận nhầm lẫn chuẩn xuất bản (300 DPI)
│       ├── kinematics/          # Phân tích Động học & Quang thông (Optical Flow, Temporal Signal)
│       ├── patchcore/           # Deep Learning Anomaly Detection (Chai tĩnh & Băng chuyền)
│       └── videos/              # Video demo bám vết & slow-motion inspection
│
├── notebooks/                   # Chuỗi Jupyter Notebooks nghiên cứu
│   ├── 02_baseline_image_anomaly_detection.ipynb # Mô hình Baseline phân loại ảnh tĩnh
│   ├── 03_stationary_bottle_motion_analysis.ipynb # Phân tích quang lưu chai đứng yên
│   └── 04_sota_spatiotemporal_vad.ipynb         # Mô hình Deep Learning Spatio-Temporal
│
├── src/                         # Gói mã nguồn Python chuẩn hóa (Package)
│   ├── data/                    # Dataset loader & Video/Image transforms
│   ├── models/                  # Định nghĩa các kiến trúc mô hình (ResNet, Farneback, R(2+1)D)
│   ├── pipelines/               # Script thực thi dòng lệnh (Train, Evaluate, Track)
│   └── utils/                   # Hàm tính metric, vẽ đồ thị 300 DPI, logger
│
├── tests/                       # Unit tests kiểm thử hệ thống
├── .gitignore                   # Loại trừ file rác, dataset nặng và model weights
├── requirements.txt             # Danh sách thư viện phụ thuộc
└── README.md                    # Tài liệu hướng dẫn nghiên cứu
```

---

## 🔬 3. Phương pháp Tiếp cận Khoa học

### 1️⃣ Baseline Phân loại Ảnh tĩnh 2D (Notebook 02)
- Trích xuất đặc trưng sâu (Deep Embeddings) thông qua **ResNet-50** đã tiền huấn luyện.
- Xây dựng **Memory Bank** lưu các vector đặc trưng của chai nước tiêu chuẩn (Normal).
- Đánh giá khoảng cách dị biệt bằng **k-Nearest Neighbors ($k$-NN)** kết hợp khoảng cách Euclidean để tính điểm dị thường (Anomaly Score).

### 2️⃣ Phân tích Động học & Bám vết Quỹ đạo trong Chai Đứng Yên (Notebook 03)
- **MOG2 Adaptive Background Subtraction**: Khử nhiễu nền tĩnh của vỏ chai và môi trường xung quanh.
- **Dense Optical Flow (Farneback)**: Đo đạc trường vector vận tốc dòng chảy và chuyển động của hạt dị vật.
- **Centroid Trajectory Tracking**: Xác định tọa độ tâm $(x, y)$, tính vận tốc thực tế theo tỷ lệ pixel-to-mm ($mm/s$), xuất video HUD và đồ thị chuẩn bài báo khoa học 300 DPI.

### 3️⃣ Video Anomaly Detection Không - Thời gian (Notebook 04)
- Áp dụng kiến trúc mạng tích chập 3 chiều **$R(2+1)D-18$** kết hợp Spatial và Temporal Convolutions để phân tích chuỗi chuyển động dị vật liên tục trong video.

### 4️⃣ Kiểm định Dị vật trên Băng chuyền Di chuyển Liên tục (Notebook 05 & Pipeline)
- **Conveyor Bottle Tracker**: Bắt và bám vết vị trí các chai nước không nhãn mác trên băng chuyền đang chuyển động bằng phân tích năng lượng gradient Sobel-X dọc và sai phân thời gian.
- **Motion Stabilization & Spatial Registration**: Cắt ROI vùng thân chai và đưa về hệ quy chiếu đồng hành chuẩn hóa ($360 \times 720$), triệt tiêu hoàn toàn vận tốc toàn cục của băng tải ($v_{\text{bottle}} \approx 0$).
- **Kinematic Optical Flow & Spatio-Temporal Analysis**: Phân tích quang lưu Farneback, bộ lọc bọt khí động học ($v_y < 0$), bộ lọc lóa sáng (Specular Glare) và Centroid Trajectory Tracking để phán quyết `PASSED` (Đạt) hay `DEFECTIVE` (Loại bỏ).

---

## 🚀 4. Hướng dẫn Cài đặt & Sử dụng

### Cài đặt Môi trường Cục bộ (Local Environment)
```bash
# 1. Tạo môi trường ảo Python
python -m venv venv
venv\Scripts\activate      # Trên Windows

# 2. Cài đặt các thư viện phụ thuộc
pip install -r requirements.txt
```

### Chạy Thực thi Dòng lệnh (CLI Execution)
- **Kiểm định dị vật trên băng chuyền di chuyển liên tục:**
  ```bash
  python -m src.pipelines.conveyor_inspection_pipeline --simulate --output experiments/results/videos/conveyor_inspection_demo.mp4
  ```
- **Bám vết và phân tích động học video dị vật (Chai đứng yên):**
  ```bash
  python -m src.pipelines.track_motion --config configs/motion_tracking.yaml
  ```
- **Đánh giá kết quả mô hình:**
  ```bash
  python -m src.pipelines.evaluate --metrics_csv experiments/results/metrics/patchcore/baseline_metrics.csv
  ```
- **Chạy kiểm thử Unit Test:**
  ```bash
  python -m unittest discover tests
  ```

### Chạy trên Kaggle Notebook
1. Mở Kaggle và tải lên notebook trong thư mục `notebooks/` (ví dụ: `notebooks/03_stationary_bottle_motion_analysis.ipynb`).
2. Liên kết dữ liệu `nckh-2026-datasets` (hoặc dataset tương đương).
3. Bật GPU (T4 x2 hoặc P100) và chọn **Run All**.
