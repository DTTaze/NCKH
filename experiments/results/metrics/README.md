# Thư Mục Quản Lý Số Liệu Định Lượng Thực Nghiệm (Metrics)

Thư mục này lưu trữ tập trung các bảng số liệu định lượng (CSV) phục vụ báo cáo, đánh giá hiệu năng mô hình và trích xuất bảng biểu cho bài báo khoa học.

---

## Cấu Trúc Phân Cấp

```
metrics/
├── comparisons/                   # Bảng số liệu tổng hợp đối sánh giữa các mô hình (Paper Tables)
│   ├── baseline_metrics_summary.csv             # Tổng hợp các chỉ số AUROC, F1, Accuracy của Baseline
│   └── patchcore_vs_classical_summary.csv       # Bảng đối sánh PatchCore vs Pipeline Động học cổ điển
│
├── kinematics/                    # Số liệu phân hệ Động học chất lưu & Quang lưu (Motion & Optical Flow)
│   ├── kinematic_val_metrics.csv                # Đánh giá chi tiết trên tập Validation
│   ├── kinematic_test_metrics.csv               # Đánh giá chi tiết trên tập Test độc lập
│   └── kinematic_val_metrics_notebook.csv       # Kết quả đối chiếu chạy từ Jupyter Notebook 01
│
├── patchcore/                     # Số liệu phân hệ Deep Learning Anomaly Detection (Visual Memory Bank)
│   ├── baseline_metrics.csv                     # Chi tiết điểm anomaly score từng ảnh tập chai tĩnh xoay
│   ├── patchcore_conveyor_bottles_summary.csv   # Hiệu năng tổng thể trên tập chai băng chuyền
│   └── patchcore_conveyor_bottles_breakdown.csv # Đánh giá chi tiết theo từng loại dị vật (giấy, nhựa, chỉ)
│
└── system/                        # Báo cáo kiểm tra chất lượng hệ thống tích hợp
    └── conveyor_inspection_report.csv           # Báo cáo kiểm định thời gian thực trên dây chuyền
```

---

## Ý Nghĩa Từng Bảng Số Liệu

1. **`comparisons/patchcore_vs_classical_summary.csv`**:
   - Dùng làm bảng chính trong bài báo khoa học so sánh phương pháp học sâu 2D tĩnh với phương pháp quang lưu động học trong bài toán phát hiện dị vật và xử lý bọt khí.
2. **`kinematics/kinematic_test_metrics.csv`**:
   - Chứa thông số bám vết quỹ đạo, vận tốc hạt dị vật, độ tin cậy và nhãn dự đoán trên tập dữ liệu kiểm thử.
3. **`patchcore/patchcore_conveyor_bottles_breakdown.csv`**:
   - Phân tích chi tiết độ chính xác (Precision, Recall, F1) khi phát hiện từng loại dị vật cụ thể trong môi trường băng chuyền công nghiệp.
