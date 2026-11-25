# Hướng dẫn chạy Demo Luồng Quay Ngang Thân Chai (Reverse Distillation)

Script [demo_side_reverse_distillation.py](file:///d:/Documents/Documents/ABKTTeam/NCKH/NCKH/scripts/demo_side_reverse_distillation.py) chạy độc lập luồng kiểm định thân chai quay ngang bằng mô hình **Mask-Aware Reverse Distillation** (không cần mở `demo_app.py`), tự động cắt/căn chỉnh ROI `512 × 256`, phát hiện dị vật và chiếu ngược kết quả lên video gốc.

---

## 1. Chuẩn bị file trọng số (từ file `.zip` gửi riêng)

Giải nén file `.zip` trọng số sao cho có cấu trúc gồm 2 file bắt buộc sau:
```text
<thư_mục_run>/
├── calibration.json
└── checkpoint/
    └── reverse_distillation_weights.pt
```

* **Cách 1 (Khuyên dùng — dùng đường dẫn mặc định):** Giải nén trực tiếp vào:
  ```text
  kien/output/model_benchmark/pilot_phase2_roi14_v2/reverse_distillation/reverse_distillation_run_01/
  ```
* **Cách 2 (Để ở thư mục bất kỳ):** Giải nén ở đâu cũng được, khi chạy lệnh chỉ cần truyền thêm `--run-dir "đường/dẫn/tới/<thư_mục_run>"`.

---

## 2. Môi trường Python cần thiết

Cần Python có cài sẵn: `torch`, `torchvision`, `opencv-python`, `numpy`, `scikit-learn` (khuyên dùng PyTorch có CUDA để chạy nhanh ~20 giây/clip 4K; nếu máy không có GPU script sẽ tự chạy trên CPU).

Ví dụ trên máy đã có sẵn môi trường conda `py311`:
```powershell
C:\Users\thatb\anaconda3\envs\py311\python.exe --version
```

---

## 3. Lệnh chạy Demo trên một video mới

### Cách chạy chuẩn (xuất video raw có ROI động + Heatmap + Bounding Box)
```powershell
python scripts/demo_side_reverse_distillation.py `
  --video "đường/dẫn/tới/video_cần_test.MOV" `
  --output "experiments/results/videos/ket_qua_demo.mp4"
```

Nếu dùng đường dẫn trọng số giải nén ở nơi khác và môi trường `py311`:
```powershell
C:\Users\thatb\anaconda3\envs\py311\python.exe scripts/demo_side_reverse_distillation.py `
  --video "đường/dẫn/tới/video_cần_test.MOV" `
  --run-dir "đường/dẫn/tới/<thư_mục_run>" `
  --output "experiments/results/videos/ket_qua_demo.mp4"
```

### Xem ở chế độ chỉ hiện ROI `512 × 256` (tuỳ chọn)
```powershell
python scripts/demo_side_reverse_distillation.py `
  --video "đường/dẫn/tới/video_cần_test.MOV" `
  --mode roi `
  --output "experiments/results/videos/ket_qua_roi.mp4"
```

---

## 4. Bảng tham số dòng lệnh

| Tham số | Bắt buộc | Mặc định | Ý nghĩa |
| :--- | :---: | :--- | :--- |
| `--video` | Có | — | Đường dẫn tới video đầu vào (`.MOV`, `.MP4`, `.AVI`) |
| `--run-dir` | Không | `kien/output/.../reverse_distillation_run_01` | Thư mục chứa `calibration.json` và `checkpoint/` |
| `--output` | Không | `experiments/results/videos/side_rd_raw_demo.mp4` | Đường dẫn file video `.mp4` đầu ra |
| `--mode` | Không | `raw` | `raw` (overlay lên video gốc) hoặc `roi` (2 khung ROI `512×256`) |
| `--out-width` | Không | `1280` | Chiều rộng tối đa của video output khi ở chế độ `raw` |

---

## 5. Cách đọc kết quả trên video output (`--mode raw`)

* **Khung xanh dương:** Vùng ROI chuẩn hóa (`512 × 256`) bám theo chuyển động của chai.
* **Viền vàng bên trong:** Vùng lõi chất lỏng được kiểm định (`inspectable_mask`, đã loại bỏ 4% ngấn nước, 8% hai bên thành chai và 14% đáy chai).
* **Bản đồ nhiệt (Heatmap) & Box đỏ:** Vùng có điểm bất thường vượt ngưỡng `frame_threshold` (trong `calibration.json`) sẽ được khoanh box đỏ kèm nhãn điểm `Anomaly`.
* **HUD góc trên trái & Terminal:** Hiển thị điểm từng khung hình (`NORMAL` / `ABNORMAL`), `Max score` của cả chai và kết luận cuối video (`PASSED` hoặc `DEFECTIVE`).
