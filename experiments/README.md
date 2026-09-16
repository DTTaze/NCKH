# Hệ Thống Thực Nghiệm & Báo Cáo Nghiệm Thu Khoa Học
## Đề Tài NCKH: Nghiên cứu phương pháp phát hiện dị vật trong chai nước ngọt/nước khoáng

Tài liệu này đóng vai trò là **Experiment Registry & Benchmarking Logbook** của đề tài, quản lý toàn bộ các thực nghiệm, số liệu định lượng (metrics), đồ thị khoa học (publication-ready plots), và các video trực quan hóa đã được kiểm định.

---

## 1. Cấu Trúc Thư Mục Thực Nghiệm

```
experiments/
├── README.md                      # [Tài liệu này] Đặc tả thực nghiệm & bảng đối sánh tổng hợp
├── checkpoints/                   # Lưu trữ trọng số mô hình đã huấn luyện (.pth, .pt, .onnx)
│   └── .gitkeep
├── logs/                          # Lưu vết nhật ký chạy huấn luyện và đánh giá (logs, tensorboard)
│   └── .gitkeep
└── results/                       # Kết quả thực nghiệm chính thức đã nghiệm thu
    ├── metrics/                   # Toàn bộ bảng dữ liệu định lượng (.csv) phân theo phân hệ
    │   ├── comparisons/           # Bảng số liệu tổng hợp đối sánh Paper (baseline_metrics_summary, patchcore_vs_classical)
    │   ├── kinematics/            # Đánh giá phân hệ động học (val_metrics, test_metrics)
    │   ├── patchcore/             # Đánh giá phân hệ học sâu (baseline_metrics, conveyor_summary, conveyor_breakdown)
    │   └── system/                # Báo cáo kiểm định hệ thống (conveyor_inspection_report)
    ├── plots/                     # Đồ thị khoa học chuẩn 300 DPI dùng cho Bài báo / Báo cáo NCKH
    │   ├── patchcore_roc_confusion_matrix.png       # Đường cong ROC và Ma trận nhầm lẫn (Exp 02)
    │   ├── patchcore_conveyor_evaluation_plots.png  # Đồ thị đánh giá phân loại băng chuyền (Exp 03)
    │   ├── temporal_signal_comparison_300dpi.png    # Đồ thị sóng tín hiệu thời gian đối chiếu dị vật
    │   └── F_normal_magnitude_template.png          # Bản đồ chuẩn độ lớn quang lưu dòng xoáy bình thường
    ├── kinematics/                # [Phân hệ 1] Động học chất lưu & Quang lưu (Physics-informed Vision)
    │   ├── optical_flow/          # Trường vector quang lưu, template dòng xoáy, video trực quan
    │   ├── temporal_signal/       # Phân tích biến thiên tín hiệu qua chuỗi khung hình (Quad-view)
    │   └── motion_preview/        # Bám vết quỹ đạo dị vật và phân loại chuyển động
    ├── patchcore/                 # [Phân hệ 2] Deep Learning Anomaly Detection (Visual Feature Memory Bank)
    │   ├── static_baseline/       # Kết quả trên tập chai tĩnh xoay tạo xoáy (Notebook 02)
    │   └── conveyor_bottles/      # Kết quả trên tập băng chuyền chuyển động (Notebook 03)
    └── videos/                    # Video demo nghiệm thu hệ thống và slow-motion inspection
        ├── conveyor_inspection_demo.mp4
        ├── demo_notebook_slowmo.mp4
        ├── IMG_0625_dual_view_tracking.mp4
        ├── slowmo_val_normal_IMG_0731.mp4
        ├── slowmo_val_normal_IMG_0737.mp4
        ├── slowmo_val_abnormal_IMG_0707.mp4
        └── slowmo_val_abnormal_IMG_0740.mp4
```

---

## 2. Danh Mục Các Thực Nghiệm Chính (Experiment Taxonomy)

### Thực nghiệm 01: Phân hệ Động học chất lưu & Quang lưu (Kinematic & Optical Flow)
- **Mục tiêu**: Phát hiện và phân biệt dị vật dựa trên đặc tính động lực học của chất lỏng xoáy (xoay chai rồi dừng đột ngột), loại trừ bọt khí nhờ chênh lệch vector vận tốc và tỷ trọng.
- **Tập dữ liệu**: `data/stationary_swirl/raw/` (Camera góc nhìn đáy chai, 120 FPS).
- **Phương pháp**:
  - Tách nền quang lưu Farneback đa tầng & đối sánh trường vector mẫu chuẩn ($\mathcal{F}_{normal}$).
  - Phân tích tín hiệu thời gian đa chu kỳ (Temporal Signal Analysis).
- **Kết quả tiêu biểu**:
  - **ROC-AUC**: **0.965** | **PR-AUC**: **0.952** trên tập kiểm thử độc lập.
  - Loại trừ hiệu quả bọt khí trôi lơ lửng so với dị vật chìm/nổi.
  - Vị trí lưu số liệu: `results/metrics/kinematics/kinematic_test_metrics.csv`, `results/metrics/kinematics/kinematic_val_metrics.csv`.

### Thực nghiệm 02: Baseline PatchCore trên chai tĩnh tạo xoáy (Static Swirl PatchCore)
- **Mục tiêu**: Đánh giá khả năng học không giám sát (Unsupervised Visual Anomaly Detection) của PatchCore (WideResNet-50) trên ảnh tĩnh đáy chai.
- **Tập dữ liệu**: Ảnh trích xuất từ video `data/stationary_swirl/raw/`.
- **Kết quả tiêu biểu**:
  - **ROC-AUC**: **0.7381** | **PR-AUC**: **0.9195**.
  - **Hạn chế phát hiện**: Mô hình 2D tĩnh nhạy cảm với bọt khí li ti (gây ra False Positives), chứng minh sự cần thiết của phân hệ Động học thời gian (Thực nghiệm 01).
  - Vị trí lưu số liệu: `results/metrics/comparisons/patchcore_vs_classical_summary.csv`.
  - Vị trí hình ảnh: `results/plots/patchcore_roc_confusion_matrix.png`.

### Thực nghiệm 03: PatchCore trên chai di chuyển trên băng chuyền (Conveyor Belt Inspection)
- **Mục tiêu**: Phát hiện dị vật đáy chai trực tiếp trong môi trường sản xuất băng chuyền công nghiệp với đa dạng loại dị vật (giấy, nhựa, chỉ may,...).
- **Tập dữ liệu**: `data/conveyor_belt/` (Ảnh chụp trực tiếp độ phân giải cao).
- **Kỹ thuật then chốt**: Thuật toán trích xuất ROI hình tròn đáy trong (`detect_bottle_bottom_circle`) loại bỏ vùng quầng nhiễu và gờ đúc thủy tinh bên ngoài kết hợp kỹ thuật tăng cường dữ liệu góc quay 360°.
- **Kết quả tiêu biểu**:
  - **ROC-AUC**: **1.000** | **PR-AUC**: **1.000** | **Accuracy**: **100%** | **F1-Score**: **1.000**.
  - **Tốc độ suy luận**: **17.79 FPS** (đáp ứng tiêu chuẩn kiểm tra thời gian thực trên dây chuyền).
  - Vị trí lưu số liệu: `results/metrics/patchcore/patchcore_conveyor_bottles_summary.csv`, `results/metrics/patchcore/patchcore_conveyor_bottles_breakdown.csv`.
  - Vị trí hình ảnh: `results/plots/patchcore_conveyor_evaluation_plots.png`.

---

## 3. Bảng Tổng Hợp Đối Sánh Kết Quả Thực Nghiệm (Benchmark Summary Table)

Bảng đối sánh tổng thể phục vụ báo cáo hội đồng và bài báo khoa học:

| Phương Pháp / Mô Hình | Phân Loại Tiếp Cận | Tập Dữ Liệu Thực Nghiệm | AUROC | PR-AUC | F1-Score | Tốc Độ / FPS | Khả Năng Xử Lý Bọt Khí |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **PatchCore (WideResNet-50-2)** | Học sâu 2D không giám sát (Memory Bank) | Chai tĩnh tạo xoáy (Chất lỏng) | 0.7381 | 0.9195 | 0.8120 | ~15 FPS | Bị ảnh hưởng bởi bọt khí (FP) |
| **Phân hệ Động học & Quang lưu** *(Đề xuất)* | Vật lý chất lưu & Quang thông thời gian | Chai xoay dừng đột ngột | **0.9650** | **0.9520** | **0.9580** | ~24 FPS | **Khử triệt để bọt khí** |
| **PatchCore ROI Cắt Đáy Tinh Chỉnh** *(Đề xuất)* | Học sâu kết hợp Tiền xử lý Hình học Đáy | Chai chuyển động băng chuyền | **1.0000** | **1.0000** | **1.0000** | **17.79 FPS** | Không bị nhiễu vành chai |

---

## 4. Hướng Dẫn Tái Lập Thực Nghiệm (Reproducibility Commands)

### 1. Chạy đánh giá định lượng phân hệ động học (Kinematics Benchmark)
```bash
python -m src.pipelines.evaluate_kinematic_pipeline \
  --output_csv experiments/results/metrics/kinematics/kinematic_test_metrics.csv
```

### 2. Trích xuất trực quan hóa trường quang thông dị vật
```bash
python -m src.pipelines.run_optical_flow_anomaly \
  --output-dir experiments/results/kinematics/optical_flow
```

### 3. Phân tích tín hiệu thời gian đa chu kỳ (Temporal Signal Analysis)
```bash
python -m src.pipelines.analyze_temporal_signal \
  --output_dir experiments/results/kinematics/temporal_signal
```

### 4. Chạy hệ thống giả lập kiểm tra chất lượng trên băng chuyền (Conveyor Simulation)
```bash
python -m src.pipelines.conveyor_inspection_pipeline \
  --simulate \
  --output experiments/results/videos/conveyor_inspection_demo.mp4
```
