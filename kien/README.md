# Benchmark phát hiện dị vật theo từng frame (4 mô hình Anomaly Detection + 3 baseline CV)

Điểm tổng hợp và so sánh chính là [`notebooks/04_frame_level_model_comparison.ipynb`](notebooks/04_frame_level_model_comparison.ipynb). Hệ thống tách riêng từng mô hình phát hiện dị vật một lớp thành các notebook và CLI độc lập, dùng chung giao thức dữ liệu, mặt nạ ROI chất lỏng chuẩn hóa `512×256`, quy tắc hiệu chỉnh ngưỡng trên `val_calibration` normal (`quantile=0.99`, `primary_pooling="max"`) và công thức metric/bootstrap theo cụm video trong `src/benchmark/`:

- **Bốn mô hình phát hiện dị vật chính (`PRIMARY_ANOMALY_MODELS`):**
  1. **PaDiM** (`src/models/padim/`, `scripts/models/padim/export_existing.py`): tái sử dụng checkpoint và ngưỡng đã khóa từ Phase 2/Phase 3, kiểm tra đối chiếu parity tuyệt đối trước khi đưa vào hợp đồng chung.
  2. **PatchCore** ([`notebooks/05_patchcore_frame_benchmark.ipynb`](notebooks/05_patchcore_frame_benchmark.ipynb), `src/models/patchcore/`, `scripts/models/patchcore/{fit,calibrate,score}.py`): trích đặc trưng patch cục bộ (`ResNet18` layers 2–3), lọc theo vùng hỗ trợ chất lỏng, giảm chiều bằng *greedy k-Center coreset* và chấm điểm bằng khoảng cách láng giềng gần nhất có trọng số mật độ.
  3. **EfficientAD** ([`notebooks/06_efficientad_frame_benchmark.ipynb`](notebooks/06_efficientad_frame_benchmark.ipynb), `src/models/efficientad/`, `scripts/models/efficientad/{fit,calibrate,score}.py`): kiến trúc Teacher–Student (PDN) kết hợp Global Autoencoder; tách bạch thống kê chuẩn hóa bản đồ nội bộ (ước lượng trên tập con video `train_normal`) khỏi ngưỡng quyết định chung trên `val_calibration`.
  4. **Reverse Distillation** ([`notebooks/07_reverse_distillation_frame_benchmark.ipynb`](notebooks/07_reverse_distillation_frame_benchmark.ipynb), `src/models/reverse_distillation/`, `scripts/models/reverse_distillation/{fit,calibrate,score}.py`): Encoder đa tỉ lệ (`layer1`–`layer3`), nút cổ chai một lớp (*One-Class Embedding*) và Decoder khôi phục ngược; chọn epoch tốt nhất trên tập con video `train_normal` giám sát nội bộ (không nhìn `val_calibration` hay `test`).
- **Ba baseline thị giác máy tính phụ (`CV_BASELINE_MODELS`):**
  - `CV_Reference`, `CV_Gradient`, `CV_DoG` được giữ nguyên trong bảng baseline phụ của notebook 04 và [`notebooks/03_full_frame_level_benchmark.ipynb`](notebooks/03_full_frame_level_benchmark.ipynb).

## Cấu trúc thư mục

- `configs/frame_anomaly_models.yaml`: cấu hình giao thức chung (`study_id`, `study_status`, `input_size`, `calibration`, `evaluation`) và siêu tham số riêng của từng mô hình.
- `configs/phase2_baselines.yaml`: cấu hình tiền xử lý Phase 1/2, split dữ liệu và baseline CV/PaDiM.
- `src/benchmark/`: module dùng chung (`data.py`, `protocol.py`, `scoring.py`, `calibration.py`, `metrics.py`, `comparison.py`).
- `src/models/{padim,patchcore,efficientad,reverse_distillation}/`: adapter và hàm fit/calibrate/score của từng mô hình.
- `scripts/models/`: CLI độc lập cho từng mô hình.
- `output/model_benchmark/<study_id>/`: thư mục lưu artifact chuẩn hóa của từng mô hình (`checkpoint/`, `calibration.json`, `test_frame_scores.csv`, `coverage_by_video.csv`, `failed_frames.csv`, `protocol.json`), file khóa môi trường `environment.json` và thư mục tổng hợp `comparison/`.
- `tests/test_frame_anomaly_models_benchmark.py`: bộ kiểm thử bắt buộc về chống rò rỉ split/group, hash provenance, frame key, save/load/predict, calibration, metric từ ma trận nhầm lẫn, paired cluster bootstrap theo video và đường dẫn Unicode trên Windows.

## Hướng dẫn lệnh chạy CLI

Chạy từ thư mục `NCKH/kien/`:

```powershell
# 1. Xuất và xác minh tham chiếu PaDiM hiện có từ Phase 2/3
python -m scripts.models.padim.export_existing --verify-frames 5

# 2. Huấn luyện, hiệu chỉnh ngưỡng và chấm điểm tập test cho PatchCore
python -m scripts.models.patchcore.fit --device cuda
python -m scripts.models.patchcore.calibrate --device cuda
python -m scripts.models.patchcore.score --device cuda

# 3. Huấn luyện, hiệu chỉnh ngưỡng và chấm điểm tập test cho EfficientAD
python -m scripts.models.efficientad.fit --device cuda
python -m scripts.models.efficientad.calibrate --device cuda
python -m scripts.models.efficientad.score --device cuda

# 4. Huấn luyện, hiệu chỉnh ngưỡng và chấm điểm tập test cho Reverse Distillation
python -m scripts.models.reverse_distillation.fit --device cuda
python -m scripts.models.reverse_distillation.calibrate --device cuda
python -m scripts.models.reverse_distillation.score --device cuda

# 5. Chạy toàn bộ bộ kiểm thử
python -m pytest -q
```

## Chạy các Notebook

- Mở `notebooks/05_patchcore_frame_benchmark.ipynb`, `notebooks/06_efficientad_frame_benchmark.ipynb`, `notebooks/07_reverse_distillation_frame_benchmark.ipynb` để xem chi tiết từng mô hình. Mặc định `FORCE_RERUN = False` giúp đọc nhanh artifact đã tạo; đổi `FORCE_RERUN = True` khi muốn chạy lại từ đầu.
- Mở `notebooks/04_frame_level_model_comparison.ipynb` từ `kien/` hoặc `kien/notebooks/` để kiểm tra hợp đồng của cả 4 mô hình anomaly chính, xuất bảng metric theo frame (`pilot`), khoảng tin cậy 95% theo cụm video, chênh lệch ghép cặp so với PaDiM, bảng phụ 3 baseline CV, đường cong ROC/PR, phân tích lỗi theo loại dị vật và gallery nhiệt đồ song song trên cùng frame key.
- Lưu ý khoa học: Bộ test `phase2_run_02` (3.107 frame từ 25 video) đã từng được dùng để phân tích lỗi nên mọi bảng kết quả trên bộ dữ liệu này được gắn nhãn **`pilot`**. Đánh giá công bố cuối cùng cần thực hiện trên tập holdout video/session mới dưới một `study_id` riêng.


## Metadata ROI workflow

Phase 1 now exports resolution-independent ROI JSONL by default. Phase 2 and Phase 3
reconstruct model inputs from original videos with a shared loader. See
[ROI metadata schema, commands and migration](docs/ROI_METADATA.md).
The previous PNG experiment configuration is preserved in
`configs/phase2_baselines_legacy.yaml`.
