# Notebooks — Chuỗi Jupyter Notebooks Nghiên cứu

Thư mục chứa các notebook thực nghiệm chính cho từng góc camera và notebook xuất trọng số trên Kaggle.

## Danh sách Notebooks

| Đường dẫn | Mục đích |
| :--- | :--- |
| [`01_water_surface_inspection.ipynb`](01_water_surface_inspection.ipynb) | Kiểm định mặt nước & ngấn nước góc nghiêng (`YOLOv8-seg` + `PatchCore`). |
| [`02_bottle_bottom_inspection.ipynb`](02_bottle_bottom_inspection.ipynb) | Kiểm định đáy chai nhìn từ trên xuống (`YOLOv8-seg` + `PatchCore`). |
| [`03_bottle_motion_tracking.ipynb`](03_bottle_motion_tracking.ipynb) | Bám vết chuyển động dị vật trong thân chai bằng trừ nền `MOG2` và quang lưu. |
| [`kaggle/build_bottom_checkpoints.ipynb`](kaggle/build_bottom_checkpoints.ipynb) | Notebook chạy trên Kaggle để huấn luyện & xuất checkpoint đáy chai vào `weights/`. |
| [`kaggle/build_water_surface_checkpoints.ipynb`](kaggle/build_water_surface_checkpoints.ipynb) | Notebook chạy trên Kaggle để huấn luyện & xuất checkpoint mặt nước vào `weights/`. |
| [`experiments/restructure_kaggle_dataset.ipynb`](experiments/restructure_kaggle_dataset.ipynb) | Tiện ích chuẩn hóa cấu trúc dataset trên Kaggle. |
| [`experiments/water_surface_video1391_fast_run.ipynb`](experiments/water_surface_video1391_fast_run.ipynb) | Thử nghiệm nhanh kiểm định mặt nước trên video `1391`. |

> Xem thêm danh mục link Kaggle trực tuyến tại [`docs/technical/kaggle_notebooks.md`](../docs/technical/kaggle_notebooks.md) và chuỗi notebook benchmark luồng thân chai tại [`benchmarks/frame_anomaly/notebooks/`](../benchmarks/frame_anomaly/notebooks/).
