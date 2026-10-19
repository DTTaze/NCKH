# Thí nghiệm phát hiện dị vật trong chai (Kiên)

Các bước chính: Phase 1 tách và chuẩn hóa vùng chất lỏng; Phase 2 tạo manifest, huấn luyện baseline CV/PaDiM, hiệu chỉnh và đánh giá. Kết quả Phase 2 hiện là thí nghiệm pilot; chi tiết và giới hạn nằm trong [kế hoạch Phase 2](docs/IMPLEMENTATION_PLAN_PHASE_2.md) và [kế hoạch hoàn thiện](docs/IMPLEMENTATION_PLAN_PHASE_2_COMPLETION.md).

## Cấu trúc

| Thư mục/file | Nội dung |
| --- | --- |
| `notebooks/` | Notebook Phase 1, Phase 2 và các thử nghiệm trước đó; `backup/` chứa bản sao dự phòng. |
| `docs/` | Kế hoạch và tiêu chí kiểm chứng Phase 2. |
| `src/` | Mã pipeline, tiền xử lý và mô hình. |
| `scripts/phase2/` | CLI audit → split → export → fit → calibrate → evaluate. |
| `configs/` | Cấu hình thí nghiệm. |
| `tests/` | Kiểm thử Phase 2. |
| `run_baseline.py`, `run_deep_learning.py`, `select_save_liquid_roi_and_preview_mp4.py` | Lệnh chạy trực tiếp cho pipeline cũ/Phase 1. |
| `data/` | Dữ liệu gốc và `source_archive.zip` (không đưa lên Git). |
| `output/` | Ảnh ROI, báo cáo và kết quả chạy; video bị Git bỏ qua, ảnh được phép theo dõi. |
| `cache/`, `scratch/` | Cache mô hình và script hỗ trợ phát triển. |

## Chạy Phase 2

Mở terminal tại `NCKH/kien`, cài `requirements.txt`, sau đó dùng CLI với cấu hình `configs/phase2_baselines.yaml`. Ví dụ:

```bash
python -m scripts.phase2.audit --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/phase2_run_02
```

Các lệnh còn lại và trình tự chi tiết nằm trong tài liệu ở `docs/`. Mở notebook từ `notebooks/`; đường dẫn dự án được xác định khi chạy từ thư mục `kien`, `NCKH` hoặc thư mục notebook.

`.gitignore` của repository loại trừ dataset nguồn và video theo đuôi file. Ảnh (`.png`, `.jpg`, `.HEIC`), báo cáo, cấu hình và trọng số mô hình không bị loại trừ theo đuôi file.
