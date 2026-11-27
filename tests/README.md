# Tests — Bộ Kiểm thử Hệ thống

Chứa các unit tests cho gói mã nguồn `src/` (sử dụng thư viện chuẩn `unittest`).

## Danh sách Test

| Tệp test | Phạm vi kiểm thử |
| :--- | :--- |
| [`test_conveyor_pipeline.py`](test_conveyor_pipeline.py) | Luồng kiểm định băng chuyền end-to-end với `ConveyorSimulator`. |
| [`test_data_pipeline.py`](test_data_pipeline.py) | Bộ nạp dữ liệu, split dataset và transforms. |
| [`test_frame_diff.py`](test_frame_diff.py) | Thuật toán sai phân khung hình (`frame_diff`). |
| [`test_kinematic_detector.py`](test_kinematic_detector.py) | Bộ phát hiện động học và lọc bọt khí/lóa sáng. |
| [`test_optical_flow.py`](test_optical_flow.py) | Tính toán trường quang lưu Farneback. |
| [`test_sweet_spot_inspector.py`](test_sweet_spot_inspector.py) | Logic vùng chụp Sweet-Spot và chọn Top-K frame trong `demo_app.py`. |

## Cách chạy

Từ thư mục gốc `NCKH/`:

```powershell
python -m unittest discover tests -v
```

> Bộ kiểm thử riêng cho benchmark luồng thân chai nằm tại [`benchmarks/frame_anomaly/tests/`](../benchmarks/frame_anomaly/tests/) (chạy bằng `python -m pytest -q` từ `benchmarks/frame_anomaly/`).
