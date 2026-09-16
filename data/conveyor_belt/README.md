# 🏭 Dataset 1: Thực nghiệm Dây chuyền Băng tải (Conveyor Belt Rig)

Tập dữ liệu phục vụ nghiên cứu bài toán **Kiểm định chất lượng đáy chai và phát hiện dị vật trên dây chuyền băng tải chuyển động**.

---

## 🏗️ Cấu trúc Thư mục

```text
data/conveyor_belt/
├── raw/                              # Dữ liệu ảnh siêu phân giải (.HEIC, .jpg) & Video (.MOV)
│   ├── normal/                       # Chai nước sạch chuẩn (Golden baseline)
│   ├── paper/                        # Dị vật mảnh giấy trắng
│   ├── plastic_piece/                # Dị vật mảnh nhựa trong/màu
│   ├── same_color_plastic_piece/     # Dị vật nhựa cùng màu với nắp/vỏ chai
│   ├── thread/                       # Dị vật sợi chỉ / vải
│   └── thread_and_paper/             # Dị vật hỗn hợp đa thành phần
│
├── processed/                        # Ảnh đĩa đáy chai đã crop ROI & chuẩn hóa (512x512)
│   └── (Cấu trúc phân lớp tương ứng với raw/)
│
└── annotations/                      # Nhãn gán phân đoạn đĩa đáy chai Roboflow COCO
    ├── _annotations.coco.json        # Tọa độ polygon lớp day_chai
    └── *.jpg                         # 10 ảnh mẫu dùng huấn luyện YOLOv8-seg
```

---

## 🔬 Đặc điểm Kỹ thuật
- **Thiết bị thu nhận:** Camera iPhone độ phân giải cao (HEIF 4032x3024) và Video QuickTime (`.MOV`).
- **Mục tiêu xử lý:**
  1. Mô hình phân đoạn đa giác **YOLOv8-seg** cắt lọc vùng đĩa đáy chai, khử hoàn toàn quầng lóa đỏ từ hệ thống đèn chiếu.
  2. Mô hình **PatchCore** (Backbone WideResNet-50-2) trích xuất đặc trưng đĩa đáy chai sạch và phát hiện dị vật bất thường không giám sát.
