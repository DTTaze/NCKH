# 🧪 NCKH 2026: Nhận diện & Phân tích Động học Dị vật trong Chai Nước (Chai Sting Đỏ)
### *Foreign Object Detection and Spatio-Temporal Kinematics in Bottled Beverage using Multi-Camera Setup*

---

## 📌 1. Giới thiệu Đề tài Nghiên cứu
Dự án Nghiên cứu Khoa học (NCKH) 2026 tập trung giải quyết bài toán kiểm định chất lượng sản phẩm tự động trong dây chuyền đóng chai nước giải khát bằng **Thị giác Máy tính (Computer Vision)** và **Học sâu (Deep Learning)**:
- **Đối tượng thử nghiệm:** Chai nước giải khát **Sting dâu màu đỏ** (môi trường chất lỏng có màu, đặt ra bài toán quang học mới về hấp thụ ánh sáng, phản xạ và tán xạ phức tạp hơn so với nước tinh khiết).
- **Thiết lập hệ thống thu nhận hình ảnh 3 góc camera đồng bộ (3-Camera Multi-View Setup):**
  1. 📷 **Góc 1: Camera từ trên xuống (Top-down View)** — Chiếu thẳng đứng từ trên xuống đáy chai để quan sát dị vật chìm, cặn đáy và phân biệt bọt khí tự nhiên.
  2. 📷 **Góc 2: Camera chụp xiên qua mặt nước tại miệng chai (Angled View through Water Surface)** — Góc nghiêng hướng qua ngấn nước và mặt thoáng chất lỏng tại miệng chai, kết hợp phân đoạn đa giác YOLOv8-seg để phát hiện dị vật nổi, rác bám mép và dị vật lơ lửng.
  3. 📷 **Góc 3: Camera quay chai di chuyển trên băng chuyền (Conveyor Tracking View)** — Quay ngang trực diện thân chai khi di chuyển liên tục trên băng tải, phục vụ bám vết đồng hành (Conveyor Bottle Tracker), ổn định ROI chuyển động và phân tích động học không-thời gian.
- **Dị vật / vật thể lạ thực nghiệm (Foreign Objects):** Tập trung vào các dị vật thực tế gồm **mảnh giấy, mảnh vải vụn**, sợi chỉ, mảnh nhựa hoặc dị vật được kéo trên băng tải trong điều kiện rung lắc động học.
- **Đo đạc động học định lượng:** Tách biệt chuyển động của hạt dị vật khỏi nền rung lắc của chai, đo vận tốc tức thời ($v$), gia tốc ($a$) và quỹ đạo 2D không-thời gian $(x_t, y_t)$ của dị vật.

---

## 🏗️ 2. Cấu trúc Thư mục Chuẩn Nghiên cứu Khoa học

Repository được tổ chức theo tiêu chuẩn dự án nghiên cứu học thuật mô-đun hóa:

```text
NCKH/
├── configs/                     # Cấu hình siêu tham số thí nghiệm (YAML)
│   ├── baseline_config.yaml     # Mô hình baseline ảnh tĩnh 2D (ResNet + k-NN)
│   ├── conveyor_inspection.yaml # Pipeline kiểm định chai nước trên băng chuyền
│   ├── motion_tracking.yaml     # Cấu hình bám vết quang lưu & trừ nền MOG2
│   └── sota_vad_config.yaml     # Cấu hình Video Anomaly Detection R(2+1)D
│
├── data/                        # Quản lý tập dữ liệu nghiên cứu
│   ├── bottle_bottom_inspection/# Thực nghiệm kiểm định đáy chai (Top-down view)
│   │   ├── dataset/             # Dữ liệu phân loại (normal & foreign_object)
│   │   └── yolo_segmentation/   # Dữ liệu phân đoạn đĩa đáy chai kèm nhãn COCO
│   ├── conveyor_belt_inspection/# Thực nghiệm kiểm định băng chuyền
│   │   ├── angled_view/         # Dữ liệu góc nghiêng (JPEG RGB 95)
│   │   ├── horizontal_view/     # Dữ liệu góc ngang (video MOV)
│   │   ├── top_down_view/       # Dữ liệu góc trên xuống (JPEG RGB 95)
│   │   ├── water_surface_segmentation/ # Dữ liệu phân đoạn mặt nước kèm nhãn COCO
│   │   └── metadata.csv         # Bảng tra cứu thuộc tính dữ liệu
│   └── archive_heic/            # Lưu trữ bảo tồn ảnh gốc HEIC từ iPhone (117 MB)
│
├── docs/                        # Tài liệu học thuật đề tài
│   ├── guides/                  # Hướng dẫn chạy demo & sử dụng hệ thống
│   │   ├── demo_app.md          # Hướng dẫn chạy Streamlit Demo (demo_app.py)
│   │   └── demo_side_reverse_distillation.md # Hướng dẫn demo luồng thân chai (RD)
│   ├── reports/                 # Báo cáo học thuật đề tài 33
│   │   ├── 01_proposal/         # Đề cương NCKH (De_cuong_NCKH_De_tai_33.docx)
│   │   ├── 02_progress/         # Báo cáo & slide tiến độ (Bao_cao_tien_do_De_tai_33.*)
│   │   └── 03_final/            # Báo cáo tổng kết, slides/, drafts/, backup/, images/
│   ├── technical/               # Đặc tả kỹ thuật & kế hoạch thực hiện
│   ├── reference/               # Báo cáo tham khảo đề tài 40 (Bao_cao_tong_ket_De_tai_40_Tham_khao.*)
│   └── guidelines/              # Biểu mẫu & quy định (Ke_hoach_Hoi_thao_NCKH_Sinh_vien_2026.xlsx,...)
│
├── notebooks/                   # Chuỗi Jupyter Notebooks nghiên cứu chuẩn hóa
│   ├── 01_water_surface_inspection.ipynb # Kiểm định mặt nước & ngấn nước (YOLOv8-seg + PatchCore)
│   ├── 02_bottle_bottom_inspection.ipynb # Kiểm định đáy chai (YOLOv8-seg + PatchCore)
│   ├── 03_bottle_motion_tracking.ipynb   # Bám vết thân chai bằng sai phân chuyển động & trừ nền
│   ├── kaggle/                  # Notebooks xuất checkpoint trên Kaggle
│   │   ├── build_bottom_checkpoints.ipynb
│   │   └── build_water_surface_checkpoints.ipynb
│   └── experiments/             # Notebooks thử nghiệm rút gọn & tiện ích dữ liệu
│
├── benchmarks/                  # Module chuyên sâu Frame-level Anomaly Detection Benchmark
│   └── frame_anomaly/           # 4 mô hình: PaDiM, PatchCore, EfficientAD, Reverse Distillation
│       ├── annotations/         # Ground truth gán nhãn từng frame
│       ├── configs/             # Cấu hình benchmark và siêu tham số
│       ├── notebooks/           # Chuỗi notebook 01 -> 07 phân tích và so sánh
│       ├── scripts/             # CLI độc lập fit, calibrate, score
│       ├── src/                 # Benchmark engine & Model adapters
│       ├── tests/               # Unit tests cho benchmark
│       └── README.md            # Hướng dẫn chi tiết benchmark
│
├── scripts/                     # Scripts thực thi dòng lệnh độc lập
│   ├── demo_side_reverse_distillation.py
│   ├── export_patchcore_weights.py
│   └── infer_bottle_bottom_video.py
│
├── src/                         # Gói mã nguồn Python chuẩn hóa (Package)
│   ├── data/                    # Dataset loader, ConveyorSimulator & Transforms
│   ├── models/                  # Kiến trúc mô hình (ConveyorTracker, KinematicDetector, OpticalFlow)
│   ├── pipelines/               # Script thực thi pipeline (ConveyorInspection, Track, Train)
│   └── utils/                   # Metrics, Visualizer, Logger
│
├── tests/                       # Unit tests kiểm thử hệ thống
├── demo_app.py                  # Ứng dụng Streamlit Demo nghiệm thu 3 luồng
├── .gitignore                   # Loại trừ file rác, dataset nặng và model weights
├── requirements.txt             # Danh sách thư viện phụ thuộc (UTF-8)
└── README.md                    # Tài liệu hướng dẫn nghiên cứu
```

---

## 🔬 3. Phương pháp Tiếp cận Khoa học

### 1️⃣ Kiểm định Mặt Nước & Ngấn Nước Xiên Miệng Chai (Camera Góc 2 - Notebook 01)
- Áp dụng **YOLOv8-seg** để phân đoạn đa giác chính xác đường ngấn nước (water surface meniscus) và vùng mặt thoáng tại miệng chai Sting đỏ.
- Trích xuất đặc trưng vùng mặt nước và phát hiện dị vật nổi (mảnh giấy, vải lơ lửng bám mép) bằng mô hình dị thường không giám sát **PatchCore**.

### 2️⃣ Baseline & Kiểm Định Đáy Chai Nhìn Từ Trên Xuống (Camera Góc 1 - Notebook 02)
- Phân đoạn đĩa đáy chai loại bỏ quầng lóa đỏ ngoại biên của chai Sting.
- Trích xuất đặc trưng sâu (Deep Embeddings) thông qua **WideResNet-50-2 / ResNet-50** đã tiền huấn luyện kết hợp Memory Bank và coreset subsampling để phát hiện dị vật chìm (giấy, vải, cặn lạ) ở đáy chai.

### 3️⃣ Bám Vết & Phân Tích Động Học Sai Phân Chuyển Động (Notebook 03)
- **MOG2 Adaptive Background Subtraction & Motion Difference**: Khử nhiễu nền tĩnh của vỏ chai, bắt chuyển động trôi lơ lửng của dị vật vải/giấy trong dung dịch nước ngọt.
- **Dense Optical Flow (Farneback)**: Đo đạc trường vector vận tốc dòng chảy và chuyển động của dị vật.
- **Centroid Trajectory Tracking**: Xác định tọa độ tâm $(x, y)$, tính vận tốc thực tế ($mm/s$), xuất video HUD và đồ thị chuẩn bài báo khoa học 300 DPI.

### 4️⃣ Kiểm Định Chai Di Chuyển Liên Tục Trên Băng Chuyền (Camera Góc 3 - Pipeline Băng Chuyền)
- **Conveyor Bottle Tracker**: Bắt và bám vết vị trí các chai nước trên băng chuyền đang chuyển động bằng phân tích năng lượng gradient Sobel-X dọc và sai phân thời gian.
- **Motion Stabilization & Spatial Registration**: Cắt ROI vùng thân chai và đưa về hệ quy chiếu đồng hành chuẩn hóa ($360 \times 720$), triệt tiêu hoàn toàn vận tốc toàn cục của băng tải ($v_{\text{bottle}} \approx 0$).
- **Kinematic Optical Flow & Spatio-Temporal Analysis**: Phân tích quang lưu Farneback, bộ lọc bọt khí động học ($v_y < 0$), bộ lọc lóa sáng (Specular Glare) trên nền chai Sting đỏ và Centroid Trajectory Tracking để phán quyết `PASSED` (Đạt) hay `DEFECTIVE` (Dị vật giấy/vải).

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
Các notebook nghiên cứu đã được cấu hình sẵn và lưu trữ trực tuyến trên Kaggle:
- 🍾 **Kiểm định Đáy Chai (YOLOv8-seg + PatchCore):** [Kaggle Notebook](https://www.kaggle.com/code/dangthtai/bottle-bottom-inspection-yolo-patchcore/notebook)
- 🌊 **Kiểm định Mặt Nước & Ngấn Nước (YOLOv8-seg + PatchCore):** [Kaggle Notebook](https://www.kaggle.com/code/dangthtai/notebooka60a0ab9d7)
- 📦 **Xuất Checkpoint Đáy Chai (Demo Local):** [Kaggle Output](https://www.kaggle.com/code/binguynynnhi/notebook836caab881/output?scriptVersionId=373859794) (`notebooks/kaggle/build_bottom_checkpoints.ipynb`)
- 📦 **Xuất Checkpoint Mặt Nước (Demo Local):** [Kaggle Output](https://www.kaggle.com/code/dangthtai/kaggle-build-water-surface-checkpoints/output?scriptVersionId=373858014) (`notebooks/kaggle/build_water_surface_checkpoints.ipynb`)
- 🖥️ **Chạy Demo Trực Quan (Streamlit):** Xem hướng dẫn tại [`docs/guides/demo_app.md`](docs/guides/demo_app.md) và [`docs/guides/demo_side_reverse_distillation.md`](docs/guides/demo_side_reverse_distillation.md)
- 📖 **Chi tiết cấu hình và hướng dẫn:** Xem tại [docs/technical/kaggle_notebooks.md](file:///D:/PARA%20Method/Project/NCKH/docs/technical/kaggle_notebooks.md)

1. Mở notebook trên Kaggle qua các đường link trên (hoặc tải tệp `.ipynb` trong thư mục `notebooks/` lên).
2. Liên kết dữ liệu `dangthtai/bottle-bottom-dataset` (hoặc dataset NCKH tương đương).
3. Bật GPU (T4 x2 hoặc P100), bật Internet ON và chọn **Run All**.

---

## 📊 5. Báo cáo Tổng kết & Slide Thuyết trình (NCKH 2026)

### Tài liệu Báo cáo & Trình chiếu
- **Báo cáo tổng kết 3 phân hệ:** `docs/reports/03_final/De_tai_33_Bao_cao_tong_ket_3_phan_he.pdf` (và nguồn LaTeX `.tex`)
- **Báo cáo chuyên sâu Đáy chai & Mặt nước:** `docs/reports/03_final/subsystems/De_tai_33_Phan_he_Day_chai_Mat_nuoc.pdf`
- **Slide thuyết trình bản mới nhất (`v4`):** `docs/reports/03_final/slides/Bao_cao_NCKH_v4.pptx` (các bản cũ lưu tại `docs/reports/03_final/backup/`)
- **Tóm tắt nội dung slide:** `docs/reports/03_final/slides/Tom_tat_slide_Bao_cao_NCKH_3_phan_he.md`

### Tóm tắt Kết quả & Điểm nhấn Slide (`v3`)
- **Phân hệ 2 — Đáy chai (Top-down 90°, 31 ảnh 4K):**
  - `YOLOv8n-seg` cô lập đĩa đáy *petaloid* ($512 \times 512$, **Mask mAP50 = $0{,}995$**), loại bỏ hoàn toàn **quầng đỏ và lóa thành chai** (do hiệu ứng phối cảnh xuyên $16\text{ cm}$ nước đỏ và khúc xạ thành PET).
  - `PatchCore` (`WideResNet-50-2`, `layer2+layer3`, Coreset $1\%$ = **$13{,}78\text{ MB}$**, ngưỡng $\tau = 2{,}296$): **Recall $96{,}30\%$ ($26/27$)**, **F1 $94{,}55\%$**, **AUROC $88{,}89\%$**.
- **Phân hệ 3 — Mặt nước (Nghiêng 30°, 57 ảnh gốc 4K, Zero-Leakage):**
  - `YOLOv8n-seg` cắt ROI ngấn nước $1080 \times 300$ (**Mask mAP50 = $0{,}9950$**, **$28{,}2\text{ ms/ảnh}$** trên Tesla T4).
  - `PatchCore` (`WideResNet-50-2`, $9$ ảnh sạch $\rightarrow 270$ ảnh tăng cường, ngưỡng Youden $\tau = 2{,}1704$ từ Val $\rightarrow$ Test độc lập $24$ ảnh): **AUROC $98{,}39\%$**, **Recall $95{,}24\%$ ($20/21$)**, **F1 $93{,}02\%$**; bắt **$100\%$** thủy tinh, giấy vụn, băng keo, góc nghiêng.
  - Khảo sát Coreset ($1\% - 20\%$): **Coreset $1\%$** đạt **$47{,}8\text{ FPS}$ ($20{,}9\text{ ms}$)**; **Coreset $5\%$** giữ Recall **$95{,}2\%$** ở **$28{,}4\text{ FPS}$**.
- **Cấu trúc Slide `v3`:** Chia 4 phần rõ ràng (`01` Thân chai, `02` Đáy chai, `03` Mặt nước, `04` Tổng hợp & Kết luận) kèm slide giải mã quầng đỏ, sơ đồ quy trình huấn luyện/dự đoán cho từng phân hệ, biểu đồ trực quan và **1 slide Backup** thông số huấn luyện ở cuối bài.
