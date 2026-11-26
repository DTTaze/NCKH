# src — Mã nguồn Cốt lõi (Python Package)

Gói mã nguồn chính của hệ thống kiểm định dị vật chai nước và phân tích động học.

## Kiến trúc Module

- **`src/data/`** — Nạp dữ liệu, tiền xử lý và mô phỏng băng chuyền:
  - `conveyor_simulator.py`: Bộ mô phỏng video băng chuyền để kiểm thử pipeline.
  - `crop_loader.py`, `dataset.py`, `split_dataset.py`, `transforms.py`: Nạp ảnh/ROI, chia tập dữ liệu và biến đổi ảnh.
- **`src/models/`** — Các mô hình thị giác máy tính & học sâu:
  - `sweet_spot_inspector.py`: Logic vùng chụp Sweet-Spot và chọn Top-K khung hình cho `demo_app.py`.
  - `conveyor_tracker.py`, `kinematic_detector.py`, `optical_flow.py`, `frame_diff.py`, `motion_tracker.py`: Bám vết chai di chuyển và phân tích quang lưu động học.
  - `baseline_resnet.py`, `spatio_temporal_vad.py`: Mô hình baseline 2D và R(2+1)D VAD.
- **`src/pipelines/`** — Các pipeline thực thi CLI (`python -m src.pipelines.<name>`):
  - `conveyor_inspection_pipeline.py`: Chạy kiểm định trên băng chuyền (hỗ trợ `--simulate`).
  - `track_motion.py`, `analyze_temporal_signal.py`, `run_optical_flow_anomaly.py`, `render_slowmo_detection.py`.
  - `train.py`, `evaluate.py`, `evaluate_kinematic_pipeline.py`.
- **`src/utils/`** — Tiện ích dùng chung:
  - `logger.py`, `metrics.py`, `process_image_pipeline.py`, `visualizer.py`.

> **Lưu ý cho Agent:** Luồng benchmark 4 mô hình theo từng frame (`PaDiM`, `PatchCore`, `EfficientAD`, `Reverse Distillation`) nằm ở package riêng tại [`benchmarks/frame_anomaly/src/`](../benchmarks/frame_anomaly/src/). Khi import từ `benchmarks/frame_anomaly`, cần tách biệt namespace `src` (xem mẫu `_import_frame_anomaly()` trong [`demo_app.py`](../demo_app.py)).
