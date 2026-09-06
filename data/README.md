# 📁 Quản lý Dữ liệu Nghiên cứu Khoa học (Data Management)

Thư mục này tổ chức toàn bộ dữ liệu phục vụ nghiên cứu phát hiện vật thể lạ trong chai nước:

- `raw/`: Chứa dữ liệu ảnh tĩnh (`picture/`) và video thô (`video/`) thu thập từ dây chuyền thực nghiệm hoặc tải về từ Kaggle (`nckh-2026-datasets`).
- `processed/`: Dữ liệu sau khi xử lý cắt vùng quan tâm (ROI Chai nước), cân bằng sáng hoặc trích xuất khung hình.
- `annotations/`: File nhãn phân loại (CSV/JSON), tọa độ Bounding Box hoặc Ground Truth bám vết dị vật.

> **Lưu ý**: Dữ liệu video và ảnh raw có dung lượng lớn được cấu hình trong `.gitignore` để tránh đẩy lên Git repository.
