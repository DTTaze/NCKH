# Configs — Cấu hình Thực nghiệm (YAML)

Thư mục này chứa các tệp cấu hình siêu tham số cho các pipeline và mô hình trong `src/`.

| Tệp cấu hình | Mô tả | Sử dụng với |
| :--- | :--- | :--- |
| [`baseline_config.yaml`](baseline_config.yaml) | Mô hình baseline ảnh tĩnh 2D (`ResNet-50` + `k-NN` Memory Bank, kích thước `224×224`). | `src/pipelines/train.py`, `src/models/baseline_resnet.py` |
| [`conveyor_inspection.yaml`](conveyor_inspection.yaml) | Tham số theo dõi chai trên băng chuyền, vùng kiểm định (`inspection_zone`), kích thước chuẩn hóa (`360×720`) và bộ lọc quang lưu Farneback. | `src/pipelines/conveyor_inspection_pipeline.py` |
| [`motion_tracking.yaml`](motion_tracking.yaml) | Tham số trừ nền thích ứng (`MOG2`), quang lưu (`Farneback`) và bám vết tâm dị vật trong chai đứng yên. | `src/pipelines/track_motion.py` |
| [`sota_vad_config.yaml`](sota_vad_config.yaml) | Cấu hình mô hình Video Anomaly Detection không-thời gian (`r2plus1d_18`, `clip_len=16`). | `src/models/spatio_temporal_vad.py` |
