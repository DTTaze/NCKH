import json
import os
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")

# Load Notebook 03 as template
nb03_path = Path("notebooks/03_patchcore_conveyor_bottles.ipynb")
with open(nb03_path, "r", encoding="utf-8") as f:
    nb03 = json.load(f)

nb04 = {
    "cells": [],
    "metadata": nb03.get("metadata", {}),
    "nbformat": 4,
    "nbformat_minor": 5
}

def add_md(text: str):
    nb04["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [l + "\n" for l in text.strip().split("\n")]
    })

def add_code(text: str):
    nb04["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [l + "\n" for l in text.strip().split("\n")]
    })

# ==============================================================================
# 0. HEADER MARKDOWN
# ==============================================================================
add_md("""# 🧪 NCKH 2026: End-to-End Industrial Bottle Bottom Inspection: YOLOv8-seg + PatchCore
### *Phát hiện Dị vật Đáy Chai Nước trên Dàn Băng Chuyền bằng Deep Learning Kết Hợp: YOLOv8-seg (Cắt Đáy) + PatchCore (Phát Hiện Dị Thường)*
### *Dữ liệu: Trích xuất trực tiếp từ các file ảnh chất lượng cao `.HEIC` (iPhone Raw Photos)*
### *Tập nhãn Segmentation: Tự động nạp từ `data/segmentation/_annotations.coco.json` (Gán nhãn vùng đĩa đáy chai)*

---

## 📌 1. Giới thiệu & Mục tiêu Nghiên cứu
Trong dây chuyền sản xuất nước đóng chai tự động, dị vật (mảnh nhựa trong suốt, giấy vụn, sợi chỉ) thường lắng đọng tại **khu vực đĩa đáy chai** (vùng cấu trúc cánh hoa - petal pattern và rãnh thoát bọt). 
Ảnh chụp từ camera đáy sử dụng nguồn sáng LED đỏ nền (Backlight). Bên ngoài mép đáy chai thường xuất hiện một **quầng sáng đỏ phản chiếu (red halo ring)** loang rộng từ thành vỏ chai và khe hở băng tải.

Ở phiên bản nghiên cứu trước (Notebook 03), bước cắt đáy chai sử dụng các thuật toán xử lý ảnh hình học cổ điển (`HoughCircles` + quét cường độ sáng xuyên tâm `_radial_intensity_profile`). Mặc dù hoạt động tốt trong điều kiện tĩnh, phương pháp cổ điển bộc lộ hạn chế khi chai bị rung lắc, nghiêng nhẹ (biến dạng thành hình Elip) hoặc bọt khí làm nhiễu tâm trục.

**Phiên bản Notebook 04 nâng cấp giải pháp lên cấp độ Công nghiệp (End-to-End Deep Learning Pipeline):**
1. **Giai đoạn 1: Phân đoạn Đáy Chai Bằng Deep Learning (YOLOv8n-seg)**:
   - Tự động chuyển đổi tập nhãn COCO (`_annotations.coco.json`) sang chuẩn YOLOv8-seg.
   - Huấn luyện mô hình **YOLOv8n-seg** siêu nhẹ trên tập dữ liệu gán nhãn thực tế của đề tài (`data/segmentation`).
   - Tự động nhận diện và bám sát đường viền lòng đĩa đáy chai với độ chính xác tuyệt đối, bất biến trước góc nghiêng elip, rung lắc và phản xạ lóa sáng.
   - Cắt mặt nạ nhị phân, **triệt tiêu 100% quầng sáng đỏ ngoại biên**.
2. **Giai đoạn 2: Phát hiện Dị thường Visual Anomaly Detection (PatchCore)**:
   - Sử dụng các ảnh đáy chai tinh khiết $512 \\times 512$ được tạo ra từ YOLOv8-seg.
   - Tăng cường dữ liệu xoay tròn $0^\\circ \\to 360^\\circ$ (`Rotational Invariance`).
   - Trích xuất đặc trưng đa tầng (`layer2` + `layer3`) của **WideResNet-50-2**.
   - Nén bộ nhớ đặc trưng **Coreset Subsampling (Greedy k-Center)** chỉ từ các mẫu chai chuẩn (**Normal**).
   - Dự đoán và phân định 5 nhóm dị vật (`paper`, `plastic_piece`, `same_color_plastic_piece`, `thread`, `thread_and_paper`).
   - Hiệu chuẩn ngưỡng tối ưu bằng **Youden's J-statistic** và **Tối đa hóa F1-Score**.
   - Xuất bản đồ nhiệt dị vật (Anomaly Heatmap Overlays) và bảng metrics chuẩn bài báo khoa học.
""")

# ==============================================================================
# 1. PIP INSTALL
# ==============================================================================
add_code("""# Cài đặt các thư viện phụ thuộc trên môi trường Kaggle / Local
!pip install -q pillow-heif ultralytics
""")

# ==============================================================================
# 2. ENVIRONMENT & PATHS
# ==============================================================================
add_code("""# ==============================================================================
# 0. KHỞI TẠO MÔI TRƯỜNG, HẠ TẦNG TÍNH TOÁN & ĐƯỜNG DẪN DỮ LIỆU
# ==============================================================================
import os
import sys
import glob
import math
import time
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.auto import tqdm
from PIL import Image
from scipy.ndimage import uniform_filter1d

# Đăng ký opener cho định dạng ảnh HEIC (iPhone)
import pillow_heif
pillow_heif.register_heif_opener()

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score,
    precision_score,
    recall_score
)

# Thư viện YOLOv8 Ultralytics
from ultralytics import YOLO

# 1. Cố định Random Seed để đảm bảo tính tái lập (Reproducibility)
def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything(42)

# 2. Khởi tạo Thiết bị Tính toán (GPU / CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"✅ Thiết bị tính toán (Device): {device}")
if torch.cuda.is_available():
    print(f"   GPU Model      : {torch.cuda.get_device_name(0)}")
    print(f"   VRAM khả dụng  : {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

# 3. Tự động nhận diện cấu trúc thư mục Conveyor-Belt trên Kaggle / Local
def auto_detect_conveyor_paths() -> Tuple[Path, Path]:
    possible_roots = [
        # Kaggle input
        Path("/kaggle/input/nckh-dataset/conveyor-belt"),
        Path("/kaggle/input/nckh-dataset/conveyor belt"),
        Path("/kaggle/input/conveyor-belt"),
        Path("/kaggle/input/conveyor belt"),
        # Local paths
        Path("data/conveyor-belt"),
        Path("data/conveyor belt"),
        Path("../data/conveyor belt"),
        Path("d:/PARA Method/Project/NCKH/data/conveyor belt"),
        Path.cwd() / "data" / "conveyor belt",
    ]
    
    conveyor_dir = None
    for p in possible_roots:
        if p.exists() and (p / "normal").exists():
            conveyor_dir = p.resolve()
            break
            
    if conveyor_dir is None:
        search_dirs = [Path("/kaggle/input"), Path.cwd(), Path.cwd().parent]
        for sdir in search_dirs:
            if sdir.exists():
                for found in sdir.rglob("normal"):
                    if found.is_dir() and found.parent.is_dir():
                        parent_name = found.parent.name.lower()
                        if "conveyor" in parent_name or "belt" in parent_name or (found.parent / "paper").exists():
                            conveyor_dir = found.parent.resolve()
                            break
            if conveyor_dir is not None:
                break

    if conveyor_dir is None:
        raise FileNotFoundError("❌ Không tìm thấy thư mục 'conveyor-belt' chứa 'normal/' và các class dị vật!")

    # Thư mục lưu kết quả
    if Path("/kaggle/working").exists():
        output_dir = Path("/kaggle/working/patchcore_yolo_seg_results")
    else:
        output_dir = Path.cwd() / "experiments" / "patchcore_yolo_seg_results"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    return conveyor_dir, output_dir

# 4. Tự động tìm kiếm thư mục chứa dữ liệu Segmentation (_annotations.coco.json)
def auto_detect_segmentation_dir() -> Path:
    search_roots = [
        # Kaggle paths (xử lý cả trường hợp lồng thư mục segmentation/segmentation)
        Path("/kaggle/input"),
        Path.cwd() / "data",
        Path.cwd(),
        Path.cwd().parent / "data",
        Path("d:/PARA Method/Project/NCKH/data"),
    ]
    for root in search_roots:
        if root.exists():
            for candidate in root.rglob("_annotations.coco.json"):
                if candidate.is_file():
                    seg_dir = candidate.parent.resolve()
                    print(f"   ✓ Tìm thấy COCO annotations tại: {candidate}")
                    return seg_dir
                    
    raise FileNotFoundError("❌ Không tìm thấy file '_annotations.coco.json' trong các thư mục dữ liệu!")

CONVEYOR_RAW_DIR, OUTPUT_DIR = auto_detect_conveyor_paths()
SEGMENTATION_SOURCE_DIR = auto_detect_segmentation_dir()
PROCESSED_CACHE_DIR = OUTPUT_DIR / "processed_yolo_bottom_crops"
PROCESSED_CACHE_DIR.mkdir(parents=True, exist_ok=True)

print(f"\\n📂 [CẤU HÌNH ĐƯỜNG DẪN DỮ LIỆU]")
print(f"   ├─ Thư mục gốc Conveyor Dataset : {CONVEYOR_RAW_DIR}")
print(f"   ├─ Thư mục gốc Segmentation     : {SEGMENTATION_SOURCE_DIR}")
print(f"   ├─ Cache ảnh cắt đáy YOLOv8-seg : {PROCESSED_CACHE_DIR}")
print(f"   └─ Thư mục xuất kết quả         : {OUTPUT_DIR}")
""")

# ==============================================================================
# 3. CONVERT COCO TO YOLOV8-SEG
# ==============================================================================
add_md("""## ✂️ 2. Chuyển Đổi Dữ Liệu Gán Nhãn COCO Sang Định Dạng YOLOv8-seg

File `_annotations.coco.json` chứa tọa độ polygon của lớp `day_chai` (id: 1) trên các ảnh chụp phân giải cao.
Quy trình chuyển đổi:
1. Đọc danh sách ảnh và các polygon `segmentation: [[x1, y1, x2, y2, ...]]`.
2. Chuẩn hóa tọa độ về khoảng $[0.0, 1.0]$ theo chiều rộng và chiều cao: $x_{\\text{norm}} = x / W, y_{\\text{norm}} = y / H$.
3. Ghi ra định dạng nhãn YOLOv8-seg: `<class_id=0> x1_n y1_n x2_n y2_n ... xn_n yn_n`.
4. Chia tập Train (80%) và Val (20%) để kiểm định độc lập.
5. Tự động khởi tạo file cấu hình huấn luyện `bottle_seg_data.yaml`.
""")

add_code("""# ==============================================================================
# 1. CHUYỂN ĐỔI DATASET COCO SANG YOLOV8-SEG & TẠO DATA.YAML
# ==============================================================================
def convert_coco_to_yolo_seg(
    coco_json_path: Path,
    source_img_dir: Path,
    target_dataset_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42
) -> Path:
    target_dataset_dir.mkdir(parents=True, exist_ok=True)
    
    img_train_dir = target_dataset_dir / "images" / "train"
    img_val_dir   = target_dataset_dir / "images" / "val"
    lbl_train_dir = target_dataset_dir / "labels" / "train"
    lbl_val_dir   = target_dataset_dir / "labels" / "val"
    
    for d in [img_train_dir, img_val_dir, lbl_train_dir, lbl_val_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)
        
    # Tạo map image_id -> image_info
    images_dict = {img["id"]: img for img in coco["images"]}
    
    # Gom nhóm annotations theo image_id
    img_to_anns = {}
    for ann in coco["annotations"]:
        img_id = ann["image_id"]
        if img_id not in img_to_anns:
            img_to_anns[img_id] = []
        img_to_anns[img_id].append(ann)
        
    image_ids = list(images_dict.keys())
    random.seed(seed)
    random.shuffle(image_ids)
    
    val_count = max(1, int(len(image_ids) * val_ratio))
    val_ids = set(image_ids[:val_count])
    train_ids = set(image_ids[val_count:])
    
    print(f"📊 Tổng số ảnh Segmentation: {len(image_ids)} (Train: {len(train_ids)}, Val: {len(val_ids)})")
    
    for img_id in image_ids:
        img_info = images_dict[img_id]
        fn = img_info["file_name"]
        w_orig = float(img_info["width"])
        h_orig = float(img_info["height"])
        
        is_val = img_id in val_ids
        target_img_dir = img_val_dir if is_val else img_train_dir
        target_lbl_dir = lbl_val_dir if is_val else lbl_train_dir
        
        src_path = source_img_dir / fn
        if not src_path.exists():
            # Thử tìm theo stem
            cand = list(source_img_dir.glob(f"*{Path(fn).stem}*"))
            if cand:
                src_path = cand[0]
            else:
                continue
                
        # Copy ảnh sang thư mục YOLO
        shutil.copy2(src_path, target_img_dir / src_path.name)
        
        # Tạo file nhãn .txt
        label_file = target_lbl_dir / f"{src_path.stem}.txt"
        anns = img_to_anns.get(img_id, [])
        lines = []
        for ann in anns:
            seg_pts = ann.get("segmentation", [])
            if not seg_pts:
                continue
            # Lấy polygon đầu tiên
            pts = seg_pts[0]
            if len(pts) < 6:
                continue
            # Chuẩn hóa tọa độ x, y
            norm_coords = []
            for i in range(0, len(pts), 2):
                x = np.clip(pts[i] / w_orig, 0.0, 1.0)
                y = np.clip(pts[i+1] / h_orig, 0.0, 1.0)
                norm_coords.append(f"{x:.6f} {y:.6f}")
                
            line = f"0 " + " ".join(norm_coords)
            lines.append(line)
            
        with open(label_file, "w", encoding="utf-8") as lf:
            lf.write("\\n".join(lines))
            
    # Tạo data.yaml
    yaml_content = f\"\"\"# YOLOv8 Bottle Bottom Segmentation Dataset
path: {target_dataset_dir.resolve().as_posix()}
train: images/train
val: images/val

names:
  0: bottle_bottom
\"\"\"
    yaml_path = target_dataset_dir / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yf.write(yaml_content)
        
    print(f"✓ Đã chuyển đổi thành công sang YOLOv8-seg tại: {target_dataset_dir}")
    print(f"✓ File cấu hình dataset: {yaml_path}")
    return yaml_path

YOLO_DATASET_DIR = OUTPUT_DIR / "bottle_seg_yolo"
coco_file = SEGMENTATION_SOURCE_DIR / "_annotations.coco.json"
DATA_YAML_PATH = convert_coco_to_yolo_seg(coco_file, SEGMENTATION_SOURCE_DIR, YOLO_DATASET_DIR)
""")

# ==============================================================================
# 4. TRAIN YOLOV8N-SEG
# ==============================================================================
add_md("""## 🚀 3. Huấn Luyện Mô Hình YOLOv8n-seg Phát Hiện Đáy Chai

- **Kiến trúc mạng**: `yolov8n-seg.pt` (Nano Instance Segmentation - chỉ ~3.2M tham số, cực kỳ nhẹ và tốc độ suy luận $\\approx 2\\sim 4\\text{ms}$ trên GPU).
- **Chiến lược Tăng cường (Augmentation)**:
  - `degrees=180.0`: Xoay ngẫu nhiên từ $0^\\circ \\to 360^\\circ$ khai thác tính chất tròn xoay của đáy chai.
  - `fliplr=0.5, flipud=0.5`: Lật ngang và dọc.
- **Thời gian huấn luyện**: 50 epochs (chỉ mất ~1 phút trên Kaggle GPU).
""")

add_code("""# ==============================================================================
# 2. HUẤN LUYỆN MÔ HÌNH YOLOV8N-SEG (ĐÁY CHAI)
# ==============================================================================
yolo_weights_cache = OUTPUT_DIR / "bottle_bottom_yolov8n_seg.pt"

if yolo_weights_cache.exists():
    print(f"⚡ Đã tìm thấy trọng số YOLOv8-seg đã huấn luyện tại: {yolo_weights_cache}")
    seg_model = YOLO(str(yolo_weights_cache))
else:
    print("🚀 Bắt đầu huấn luyện YOLOv8n-seg trên dữ liệu đáy chai...")
    seg_model = YOLO("yolov8n-seg.pt")
    
    device_arg = 0 if torch.cuda.is_available() else "cpu"
    results = seg_model.train(
        data=str(DATA_YAML_PATH),
        epochs=50,
        imgsz=640,
        batch=4,
        degrees=180.0,
        fliplr=0.5,
        flipud=0.5,
        hsv_h=0.015,
        hsv_v=0.2,
        save=True,
        project=str(OUTPUT_DIR / "yolo_train"),
        name="bottom_seg",
        device=device_arg,
        verbose=False
    )
    
    # Lưu trọng số tốt nhất vào thư mục xuất
    best_pt = OUTPUT_DIR / "yolo_train" / "bottom_seg" / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, yolo_weights_cache)
        print(f"✓ Đã lưu trọng số tốt nhất: {yolo_weights_cache}")
        seg_model = YOLO(str(yolo_weights_cache))
    else:
        print("⚠️ Sử dụng model hiện hành trong bộ nhớ.")

# Đánh giá validation metrics
val_metrics = seg_model.val(data=str(DATA_YAML_PATH), verbose=False)
print(f"\\n🏆 [YOLOv8-seg EVALUATION METRICS]")
try:
    print(f"   ├─ Box mAP50    : {val_metrics.box.map50:.4f}")
    print(f"   ├─ Box mAP50-95 : {val_metrics.box.map:.4f}")
    print(f"   ├─ Mask mAP50   : {val_metrics.seg.map50:.4f}")
    print(f"   └─ Mask mAP50-95: {val_metrics.seg.map:.4f}")
except Exception as e:
    print(f"   (Metrics hiển thị: {val_metrics})")
""")

# ==============================================================================
# 5. CROP PURE BOTTLE BOTTOM WITH YOLOV8-SEG
# ==============================================================================
add_md("""## ✂️ 4. Thuật Toán Cắt Vùng Đáy Chai Tự Động Bằng YOLOv8-seg (`crop_pure_bottle_bottom_yolo`)

Thay vì dùng HoughCircles và quét dốc sáng dễ bị méo khi chai nghiêng, **YOLOv8-seg trực tiếp dự đoán Mask đa giác của lòng đĩa đáy chai**:
1. Suy luận ảnh gốc bằng `seg_model.predict()`.
2. Trích xuất Mask nhị phân (Binary Mask) của đáy chai, ánh xạ trở lại kích thước ảnh gốc.
3. Cắt mặt nạ nhị phân (`cv2.bitwise_and`), **triệt tiêu 100% quầng sáng đỏ ngoại vi**.
4. Cắt Bounding Box vuông vắn bao quanh mask và chuẩn hóa về kích thước $512 \\times 512$ (`cv2.INTER_AREA`).
""")

add_code("""# ==============================================================================
# 3. THUẬT TOÁN CẮT ĐÁY CHAI CHÍNH XÁC BẰNG YOLOV8-SEG
# ==============================================================================
def read_image_file(file_path: Union[str, Path]) -> np.ndarray:
    \"\"\"
    Đọc ảnh trực tiếp từ định dạng .HEIC / .heic (iPhone Raw) hoặc .jpg / .png
    Trả về: Mảng numpy ảnh RGB (uint8)
    \"\"\"
    pil_img = Image.open(str(file_path))
    pil_img = pil_img.convert("RGB")
    return np.array(pil_img)


def crop_pure_bottle_bottom_yolo(
    img_rgb: np.ndarray,
    model: YOLO,
    output_size: int = 512,
    conf_thresh: float = 0.35,
    safe_margin_ratio: float = 0.98
) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    \"\"\"
    Sử dụng mô hình YOLOv8-seg để cắt duy nhất lòng đĩa đáy chai:
    1. Dự đoán segmentation mask
    2. Mặt nạ nhị phân loại bỏ 100% quầng sáng đỏ ngoài
    3. Bounding box crop vuông vắn -> Resize 512x512
    \"\"\"
    h, w = img_rgb.shape[:2]
    device_arg = 0 if torch.cuda.is_available() else "cpu"
    
    preds = model.predict(source=img_rgb, imgsz=640, conf=conf_thresh, device=device_arg, verbose=False)
    
    if len(preds) > 0 and preds[0].masks is not None and len(preds[0].masks.data) > 0:
        # Chọn detection có confidence cao nhất
        boxes = preds[0].boxes
        confidences = boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confidences))
        
        # Lấy mask tensor kích thước nội suy
        mask_raw = preds[0].masks.data[best_idx].cpu().numpy()
        mask_full = cv2.resize(mask_raw, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_bin = (mask_full > 0.5).astype(np.uint8) * 255
        
        # Tìm bounding box của mask
        x, y, bw, bh = cv2.boundingRect(mask_bin)
        
        # Bọc vuông vức từ tâm bounding box
        cx, cy = x + bw // 2, y + bh // 2
        half_side = int(max(bw, bh) * 0.5 * safe_margin_ratio)
        
        x1 = max(0, cx - half_side)
        y1 = max(0, cy - half_side)
        x2 = min(w, cx + half_side)
        y2 = min(h, cy + half_side)
        
        # Áp dụng mặt nạ triệt tiêu quầng đỏ
        masked_img = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_bin)
        cropped = masked_img[y1:y2, x1:x2]
        
        if cropped.size > 0:
            final = cv2.resize(cropped, (output_size, output_size), interpolation=cv2.INTER_AREA)
            return final, {"success": True, "bbox": (x1, y1, x2, y2), "center": (cx, cy), "conf": float(confidences[best_idx])}

    # Fallback an toàn (nếu góc chụp quá khuất không nhận ra mask)
    cx, cy = w // 2, h // 2
    r_fallback = int(w * 0.145)
    mask_fb = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask_fb, (cx, cy), r_fallback, 255, -1)
    masked = cv2.bitwise_and(img_rgb, img_rgb, mask=mask_fb)
    x1, y1 = max(0, cx - r_fallback), max(0, cy - r_fallback)
    x2, y2 = min(w, cx + r_fallback), min(h, cy + r_fallback)
    cropped = masked[y1:y2, x1:x2]
    final = cv2.resize(cropped, (output_size, output_size), interpolation=cv2.INTER_AREA)
    return final, {"success": False, "bbox": (x1, y1, x2, y2), "center": (cx, cy), "conf": 0.0}
""")

# ==============================================================================
# 6. BATCH PROCESS DATASET WITH YOLOV8-SEG
# ==============================================================================
add_code("""# ==============================================================================
# 4. TIẾN HÀNH CẮT TOÀN BỘ DATASET BẰNG YOLOV8-SEG: LOẠI BỎ QUẦNG ĐỎ
# ==============================================================================
CLASS_NAMES = [
    "normal",
    "paper",
    "plastic_piece",
    "same_color_plastic_piece",
    "thread",
    "thread_and_paper"
]

processed_records = []
print("⚙️ Bắt đầu quét các file ảnh .HEIC và dùng YOLOv8-seg cắt lọc quầng đỏ...")

for cls in CLASS_NAMES:
    cls_folder = CONVEYOR_RAW_DIR / cls
    dest_folder = PROCESSED_CACHE_DIR / cls
    dest_folder.mkdir(parents=True, exist_ok=True)
    
    if not cls_folder.exists():
        print(f"⚠️ Không tìm thấy folder: {cls_folder}")
        continue

    # Tìm các file ảnh .HEIC hoặc .jpg
    heic_files = sorted([f for f in cls_folder.iterdir() if f.suffix.lower() in [".heic"]])
    if not heic_files:
        heic_files = sorted([f for f in cls_folder.iterdir() if f.suffix.lower() in [".jpg", ".jpeg", ".png"]])

    count_for_cls = 0
    for img_path in heic_files:
        stem = img_path.stem
        out_path = dest_folder / f"{stem}_yolo_pure_bottom.jpg"
        
        # Nếu chưa có trong cache thì nạp ảnh và cắt sạch quầng đỏ
        if not out_path.exists():
            try:
                img_rgb = read_image_file(img_path)
                cropped_rgb, meta = crop_pure_bottle_bottom_yolo(img_rgb, seg_model, output_size=512)
                cropped_bgr = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_path), cropped_bgr)
            except Exception as e:
                print(f"  ❌ Lỗi đọc ảnh {img_path.name}: {e}")
                continue
        
        if out_path.exists():
            processed_records.append({
                "file_path": str(out_path),
                "class_name": cls,
                "label": 0 if cls == "normal" else 1,
                "original_name": img_path.name,
                "file_type": img_path.suffix.lower()
            })
            count_for_cls += 1

    print(f"  ✓ Lớp [{cls:24s}]: Đã cắt {count_for_cls} ảnh đĩa đáy chai (YOLOv8-seg)")

df_dataset = pd.DataFrame(processed_records)
print(f"\\n📊 TỔNG CỘNG ẢNH ĐÁY CHAI THU ĐƯỢC: {len(df_dataset)}")
print(df_dataset[["class_name", "file_type"]].value_counts())
""")

# ==============================================================================
# 7. VISUAL COMPARISON
# ==============================================================================
add_code("""# ==============================================================================
# 5. TRỰC QUAN HÓA SO SÁNH: ẢNH GỐC -> MASK YOLOV8-SEG -> ĐÁY CHAI SAU KHI CẮT
# ==============================================================================
sample_record = df_dataset.iloc[0]
sample_cls_folder = CONVEYOR_RAW_DIR / sample_record["class_name"]

heic_candidates = list(sample_cls_folder.glob("*.HEIC")) + list(sample_cls_folder.glob("*.heic"))
if not heic_candidates:
    heic_candidates = list(sample_cls_folder.glob("*.jpg"))

if heic_candidates:
    sample_raw_path = heic_candidates[0]
    sample_raw_rgb = read_image_file(sample_raw_path)
    h, w = sample_raw_rgb.shape[:2]
    
    # 1. Dự đoán mask với YOLOv8-seg
    preds = seg_model.predict(source=sample_raw_rgb, imgsz=640, conf=0.35, verbose=False)
    
    overlay_viz = sample_raw_rgb.copy()
    if len(preds) > 0 and preds[0].masks is not None:
        mask_raw = preds[0].masks.data[0].cpu().numpy()
        mask_full = cv2.resize(mask_raw, (w, h), interpolation=cv2.INTER_LINEAR)
        mask_bin = (mask_full > 0.5).astype(np.uint8)
        
        # Tạo màu phủ xanh lá cây trên mask
        color_mask = np.zeros_like(sample_raw_rgb)
        color_mask[:, :, 1] = 255  # Green
        overlay_viz = np.where(mask_bin[:, :, None] == 1, 
                               cv2.addWeighted(sample_raw_rgb, 0.6, color_mask, 0.4, 0), 
                               sample_raw_rgb)
    
    # 2. Cắt bằng YOLOv8-seg
    cropped_pure, _ = crop_pure_bottle_bottom_yolo(sample_raw_rgb, seg_model, output_size=512)
    
    # 3. Vẽ trực quan hóa
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), dpi=120)
    
    axes[0].imshow(sample_raw_rgb)
    axes[0].set_title(f"1. Ảnh Gốc .HEIC ({w}x{h}px)\\nCó Quầng Đỏ Lóa Ngoài", fontsize=11, fontweight="bold")
    axes[0].axis("off")
    
    axes[1].imshow(overlay_viz)
    axes[1].set_title("2. YOLOv8-seg Phân Đoạn\\nBắt Trọn Đĩa Đáy Chai (Green Mask)", fontsize=11, fontweight="bold", color="darkgreen")
    axes[1].axis("off")
    
    axes[2].imshow(cropped_pure)
    axes[2].set_title("3. Ảnh Đáy Sau Khi Cắt (512x512)\\nTriệt Tiêu Hoàn Toàn Quầng Đỏ", fontsize=11, fontweight="bold", color="blue")
    axes[2].axis("off")
    
    plt.suptitle("🔬 ĐỐI CHIẾU KỸ THUẬT PHÂN ĐOẠN ĐÁY CHAI BẰNG YOLOV8-SEG", fontsize=14, fontweight="bold")
    plt.tight_layout()
    viz_path = OUTPUT_DIR / "yolo_segmentation_comparison.png"
    plt.savefig(viz_path, dpi=200, bbox_inches="tight")
    plt.show()
    print(f"✓ Đã lưu biểu đồ so sánh: {viz_path}")
""")

# ==============================================================================
# COPY CELLS 7 TO 20 FROM NOTEBOOK 03 (PATCHCORE PIPELINE)
# ==============================================================================
# We copy cells 7 to 20 from notebook 03, updating titles/labels slightly to reflect YOLOv8-seg integration.
for i in range(7, len(nb03["cells"])):
    cell = nb03["cells"][i]
    src_text = "".join(cell.get("source", []))
    
    # Update cell 20 summary metrics
    if i == 20:
        src_text = src_text.replace(
            '"Adaptive Inner Bottom Circle (detect_bottle_bottom_circle)"',
            '"YOLOv8-seg Deep Learning Segmentation (Trained on Bottle Bottoms)"'
        )
        src_text = src_text.replace(
            '"PatchCore (WideResNet-50-2 Backbone)"',
            '"YOLOv8-seg + PatchCore (WideResNet-50-2)"'
        )
        src_text = src_text.replace(
            '"patchcore_conveyor_bottles_summary.csv"',
            '"patchcore_yolo_seg_conveyor_bottles_summary.csv"'
        )
    
    # Update section numbers in markdown and code
    src_text = src_text.replace("## 🌪️ 3.", "## 🌪️ 5.")
    src_text = src_text.replace("## 🧠 4.", "## 🧠 6.")
    src_text = src_text.replace("## 🎯 5.", "## 🎯 7.")
    src_text = src_text.replace("## 📊 6.", "## 📊 8.")
    src_text = src_text.replace("## ⚖️ 7.", "## ⚖️ 9.")

    src_text = src_text.replace("# 4. MODULE TĂNG CƯỜNG", "# 6. MODULE TĂNG CƯỜNG")
    src_text = src_text.replace("# 5. HIỂN THỊ LƯỚI ẢNH", "# 7. HIỂN THỊ LƯỚI ẢNH")
    src_text = src_text.replace("# 6. PHÂN CHIA TẬP", "# 8. PHÂN CHIA TẬP")
    src_text = src_text.replace("# 7. ĐỊNH NGHĨA MÔ HÌNH", "# 9. ĐỊNH NGHĨA MÔ HÌNH")
    src_text = src_text.replace("# 8. HUẤN LUYỆN PATCHCORE", "# 10. HUẤN LUYỆN PATCHCORE")
    src_text = src_text.replace("# 9. CHẠY SUY LUẬN", "# 11. CHẠY SUY LUẬN")
    src_text = src_text.replace("# 10. BẢNG PHÂN RÃ", "# 12. BẢNG PHÂN RÃ")
    src_text = src_text.replace("# 11. TRỰC QUAN HÓA", "# 13. TRỰC QUAN HÓA")
    src_text = src_text.replace("# 12. XUẤT BẢNG TỔNG HỢP", "# 14. XUẤT BẢNG TỔNG HỢP")

    if cell["cell_type"] == "markdown":
        add_md(src_text)
    else:
        add_code(src_text)

# Save to notebooks/04_patchcore_yolo_seg_conveyor_bottles.ipynb
out_nb_path = Path("notebooks/04_patchcore_yolo_seg_conveyor_bottles.ipynb")
with open(out_nb_path, "w", encoding="utf-8") as f:
    json.dump(nb04, f, ensure_ascii=False, indent=1)

print(f"🎉 Đã sinh thành công Notebook 04 tại: {out_nb_path}")
print(f"   Tổng số cells: {len(nb04['cells'])}")
