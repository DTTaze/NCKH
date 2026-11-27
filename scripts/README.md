# Scripts — Tiện ích Thực thi Dòng lệnh Độc lập

Các script chạy trực tiếp từ terminal (chạy từ thư mục gốc `NCKH/`).

| Script | Chức năng | Ví dụ lệnh chạy |
| :--- | :--- | :--- |
| [`demo_side_reverse_distillation.py`](demo_side_reverse_distillation.py) | Demo độc lập luồng thân chai quay ngang bằng **Mask-Aware Reverse Distillation** (cắt ROI `512×256`, phủ heatmap & bbox lên video). | `python scripts/demo_side_reverse_distillation.py --video <path_to_video>` |
| [`export_patchcore_weights.py`](export_patchcore_weights.py) | Xuất trọng số `PatchCore` (`WideResNet-50-2` + Memory Bank + Threshold) cho luồng Đáy chai và Mặt nước vào `weights/`. | `python scripts/export_patchcore_weights.py --coreset-ratio 0.05` |
| [`infer_bottle_bottom_video.py`](infer_bottle_bottom_video.py) | Chạy suy luận `YOLOv8-seg` + `PatchCore` trên từng frame của video đáy chai. | `python scripts/infer_bottle_bottom_video.py --video <path_to_video>` |

> Hướng dẫn chi tiết tham số và cách chuẩn bị trọng số cho `demo_side_reverse_distillation.py` xem tại [`docs/guides/demo_side_reverse_distillation.md`](../docs/guides/demo_side_reverse_distillation.md).
