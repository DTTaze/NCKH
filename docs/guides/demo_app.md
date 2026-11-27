# Hướng Dẫn Chạy Demo Kiểm Định Chai Nước (Đầu Vào Video)

Tài liệu này hướng dẫn cách cài đặt, chuẩn bị dữ liệu và chạy ứng dụng Streamlit demo tại [`demo_app.py`](../../demo_app.py) cho **2 luồng kiểm định chính**:
1. **Luồng 1 — Đáy chai (`cam1`, Top-down):** `YOLOv8-seg` + `Sweet-Spot Virtual Trigger` + `Top-3 Mask-Aware PatchCore`
2. **Luồng 2 — Mặt nước (`cam2`, Angled 25°):** `YOLOv8-seg` + `Sweet-Spot Virtual Trigger` + `Top-5 Mask-Aware PatchCore`

*(Luồng thân chai `cam3`/`cam4` do nhóm khác xử lý riêng.)*

---

## 1. Yêu cầu Môi trường & Trọng số (Weights)

### Môi trường Conda
Môi trường đã cài đặt đầy đủ `torch`, `torchvision`, `ultralytics`, `opencv-python` và `streamlit` là **`image-processing`**:

```powershell
conda activate image-processing
```

Nếu cần kiểm tra nhanh môi trường:

```powershell
python -c "import torch, streamlit, ultralytics, cv2; print('OK', torch.__version__, streamlit.__version__)"
```

### Trọng số mô hình (`weights/`)
Đảm bảo thư mục `weights/` có đủ 4 tệp trọng số sau:
- `weights/bottle_bottom_yolov8n_seg.pt`
- `weights/bottle_bottom_patchcore.pt`
- `weights/water_surface_yolov8n_seg.pt`
- `weights/water_surface_patchcore.pt`

---

## 2. Dữ liệu Video Demo (`data/demo_videos/`)

> **Lưu ý khi clone từ GitHub:** Thư mục `data/` và các tệp video (`.MOV`, `.mp4`, ...) / trọng số (`.pt`) được loại trừ khỏi Git (`.gitignore`) để tránh nặng repository. Sau khi clone code về máy, hãy tạo thư mục `data/demo_videos/` (và `weights/`) rồi đặt các video/trọng số đúng theo cấu trúc bên dưới:

Các video mẫu cần được đặt trong thư mục `data/demo_videos/`, phân theo từng chai và góc camera:

```text
NCKH/
├── weights/
│   ├── bottle_bottom_yolov8n_seg.pt
│   ├── bottle_bottom_patchcore.pt
│   ├── water_surface_yolov8n_seg.pt
│   └── water_surface_patchcore.pt
└── data/
    └── demo_videos/
        ├── bottle1/
        │   ├── cam1/   # Video góc Đáy chai (Top-down)
        │   └── cam2/   # Video góc Mặt nước (Angled 25°)
        └── bottle2/
            ├── cam1/   # Video góc Đáy chai (Top-down)
            └── cam2/   # Video góc Mặt nước (Angled 25°)
```

*(Bạn có thể đặt tên thư mục chai tùy ý như `chai_sach/`, `chai_di_vat/`, miễn là bên trong có thư mục `cam1/` và `cam2/`.)*
Ngoài ra, bạn cũng có thể tải trực tiếp video từ máy (`.mov`, `.mp4`, `.avi`, `.mkv`) ngay trên giao diện ứng dụng mà không cần chép vào `data/demo_videos/`.

---

## 3. Khởi chạy Ứng dụng Demo

Từ thư mục gốc của dự án (`d:\PARA Method\Project\NCKH`), chạy:

```powershell
conda activate image-processing
streamlit run demo_app.py
```

Sau khi chạy, trình duyệt sẽ tự mở giao diện Streamlit (thường tại `http://localhost:8501`).

---

## 4. Hướng dẫn Sử dụng Giao diện

1. **Chọn nguồn video (Sidebar bên trái):**
   - **Video demo trong dự án (`data/demo_videos`):** Chọn bộ chai (`bottle1` hoặc `bottle2`), sau đó chọn video cho `cam1` (Đáy chai) và `cam2` (Mặt nước) ở Mục 1.
   - **Tải video từ máy (Upload):** Tải tệp video cho từng luồng tương ứng.
2. **Tham số tùy chọn (mục *Tham số Vùng chụp & Phát video* trong Sidebar):**
   - **Vùng chụp X / Y:** Khoảng tỉ lệ vùng Sweet-Spot ở giữa khung hình.
   - **Top-K Đáy chai / Mặt nước:** Số lượng khung hình đẹp nhất được chọn để PatchCore chấm điểm (mặc định `3` cho Đáy chai, `5` cho Mặt nước).
   - **Stride lấy mẫu frame & Độ phân giải phát:** Mặc định `stride = 3`, `max_side = 960` px giúp phát video mượt mà trên CPU/GPU.
   - **Độ trễ giữa các frame (giây):** Tăng lên (ví dụ `0.02`–`0.05`s) nếu muốn xem chậm hơn.
3. **Chạy kiểm định:**
   - Bấm **Phát băng chuyền & Kiểm định cả 2 luồng** (hoặc nút phát riêng từng luồng `CAM1` / `CAM2`).
   - Quan sát **Mục 2 (Băng Chuyền Trực Tiếp & Vùng Chụp)**: video sẽ phát liên tục từng frame kèm khung Sweet-Spot và đường viền YOLOv8-seg bám theo chai.
   - Ngay khi chai đi qua vùng chụp và thu đủ Top-K khung hình, **Mục 3 (Kết quả Nhận diện & Định vị Dị vật)** sẽ hiển thị ngay phán quyết (`PASSED` / `DEFECTIVE`), điểm số, ảnh vùng chụp và **Heatmap Định vị Dị vật** (giữ nguyên nền bình thường, tô nổi vùng bất thường kèm viền vàng, khung đỏ và dấu `+` tại tâm dị vật).

---

## 5. Kiểm tra Nhanh Hệ thống (Tests)

Để kiểm tra logic `SweetSpotInspector` và khả năng khởi chạy của `demo_app.py`:

```powershell
conda activate image-processing
python -m unittest tests.test_sweet_spot_inspector -v
python -m py_compile demo_app.py src/models/sweet_spot_inspector.py
```
