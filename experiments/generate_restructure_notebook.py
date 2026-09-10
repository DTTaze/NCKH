# Generator script to create notebooks/03_restructure_kaggle_dataset.ipynb
import json
from pathlib import Path

notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3 (ipykernel)",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.10.0"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

def add_md(source_text):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source_text.strip().split("\n")]
    })

def add_code(source_text):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source_text.strip().split("\n")]
    })

# ==============================================================================
# 1. Header Markdown
# ==============================================================================
add_md("""# 📦 Tái Cấu Trúc Dataset Chai Nước, Đồng Bộ Case 6 & Phân Chia Train/Val/Test
### *Đề tài NCKH 2026: Phát hiện Dị vật Chai Nước bằng Thị giác Máy tính & Động học*

---

## 🎯 Mục tiêu Toàn Diện của Notebook này:
1. **Khử bỏ lồng thư mục trùng lặp (Un-nesting)**:
   - `crop_regions/crop_regions/...` ➔ chuyển thành `crop_regions/...`
   - `video/video/...` ➔ chuyển thành `video/...`
2. **Đồng bộ hóa Case 6 vào đúng chuẩn**:
   - Thư mục rời rạc `case_6/case_6/*.MOV` được đưa vào đúng vị trí: `video/anomaly/fiber_objects/` (5 video: `IMG_0762.MOV` – `IMG_0768.MOV`).
   - Cập nhật thông số vào `metadata.csv` (VID_CASE_6_035 ➔ VID_CASE_6_039).
3. **Phân chia Tập Dữ liệu theo cấu trúc Chuẩn (`dataset/`)**:
   - Tự động tìm nạp file `split_metadata.csv`.
   - Phân bổ vào 3 tập: `train/`, `val/`, `test/` với 2 phân lớp `normal/` và `abnormal/`.
   - Case 6 (5 videos dị vật sợi) được tự động phân vào: **2 val, 3 test** thuộc nhóm `abnormal` (tương đồng với Case 5_1 và Case 5_2).
   - Sử dụng cơ chế **Hard Link** trên Linux để sao chép tức thì mà **không tốn thêm dung lượng đĩa**.
4. **Xuất bản Dataset Hoàn Chỉnh trong `/kaggle/working`**:
   - Sẵn sàng xuất thành một **Kaggle Dataset mới** dùng trực tiếp cho các mô hình Deep Learning (PatchCore, FastFlow,...) và Kinematic Pipeline.

---

### 📂 Cấu trúc Thư mục Đích Chuẩn Hóa:
```
/kaggle/working/
├── crop_regions/
│   ├── clean_backlight/crop_regions.json
│   ├── clean_reflection/crop_regions.json
│   ├── fiber_objects/crop_regions.json
│   ├── multi_paper_glass_beads/crop_regions.json
│   ├── multi_plastic_nylon_black/crop_regions.json
│   ├── shadow_bubble/crop_regions.json
│   ├── single_paper/crop_regions.json
│   └── single_plastic/crop_regions.json
├── dataset/
│   ├── split_metadata.csv              <-- ĐÃ BỔ SUNG CASE 6 (39 VIDEOS)
│   ├── train/
│   │   └── normal/                     (5 videos)
│   ├── val/
│   │   ├── normal/                     (3 videos)
│   │   └── abnormal/                   (11 videos: 9 cũ + 2 case 6)
│   └── test/
│       ├── normal/                     (3 videos)
│       └── abnormal/                   (17 videos: 14 cũ + 3 case 6)
└── video/
    ├── anomaly/
    │   ├── fiber_objects/              <-- ĐƯỢC CHUYỂN & ĐỔI TÊN TỪ case_6/ (5 videos)
    │   ├── multi_paper_glass_beads/    (3 videos)
    │   ├── multi_plastic_nylon_black/  (10 videos)
    │   ├── single_paper/               (5 videos)
    │   └── single_plastic/             (5 videos)
    ├── normal/
    │   ├── clean_backlight/            (5 videos)
    │   ├── clean_reflection/           (3 videos)
    │   └── shadow_bubble/              (3 videos)
    ├── metadata.csv                    <-- METADATA RAW 39 VIDEOS
    └── README.md
```""")

# ==============================================================================
# 2. Cell 1: Khởi tạo & Tự động quét tìm chính xác các thành phần nguồn
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 1: KHỞI TẠO THƯ VIỆN & TỰ ĐỘNG TÌM KIẾM CHÍNH XÁC CÁC NGUỒN DỮ LIỆU
# ==============================================================================
import os
import sys
import shutil
from pathlib import Path
import pandas as pd
from tqdm.auto import tqdm

print("Python version:", sys.version)

IS_KAGGLE = os.path.exists("/kaggle")
INPUT_BASE = Path("/kaggle/input") if IS_KAGGLE else Path("../data")
WORKING_DIR = Path("/kaggle/working") if IS_KAGGLE else Path("./output_restructured")

print(f"[*] Môi trường: {'Kaggle' if IS_KAGGLE else 'Local'}")
print(f"[*] Input Base: {INPUT_BASE}")
print(f"[*] Working Output: {WORKING_DIR}\\n")

# 1. TÌM THƯ MỤC CROP_REGIONS THỰC SỰ
print("[*] Đang tìm thư mục crop_regions...")
source_crop_dir = None
for p in INPUT_BASE.rglob("crop_regions"):
    if p.is_dir():
        children = [c.name for c in p.iterdir() if c.is_dir()]
        if any(c in ["clean_backlight", "fiber_objects", "single_paper", "shadow_bubble"] for c in children):
            source_crop_dir = p
            break

if not source_crop_dir:
    raise FileNotFoundError(f"Không tìm thấy thư mục crop_regions chứa các danh mục trong {INPUT_BASE}")
print(f"    [+] Tìm thấy crop_regions tại: {source_crop_dir}")
print(f"        Danh mục: {[d.name for d in source_crop_dir.iterdir() if d.is_dir()]}")

# 2. TÌM THƯ MỤC VIDEO THỰC SỰ
print("\\n[*] Đang tìm thư mục video...")
source_video_dir = None
for p in INPUT_BASE.rglob("video"):
    if p.is_dir():
        children = [c.name for c in p.iterdir()]
        if "normal" in children or "anomaly" in children:
            source_video_dir = p
            break

if not source_video_dir:
    raise FileNotFoundError(f"Không tìm thấy thư mục video chứa normal/anomaly trong {INPUT_BASE}")
print(f"    [+] Tìm thấy video tại: {source_video_dir}")
print(f"        Các thành phần: {[d.name for d in source_video_dir.iterdir()]}")

# 3. TÌM CÁC FILE CASE 6 (IMG_0762.MOV -> IMG_0768.MOV)
print("\\n[*] Đang tìm 5 file video của Case 6...")
case_6_filenames = [
    "IMG_0762.MOV",
    "IMG_0763.MOV",
    "IMG_0764.MOV",
    "IMG_0767.MOV",
    "IMG_0768.MOV"
]

case_6_files_found = {}
for fname in case_6_filenames:
    matches = list(INPUT_BASE.rglob(fname))
    if matches:
        case_6_files_found[fname] = matches[0]
        print(f"    [+] {fname} -> {matches[0]}")
    else:
        print(f"    [!] CẢNH BÁO: Không tìm thấy {fname}")

print(f"--> Tìm thấy {len(case_6_files_found)}/{len(case_6_filenames)} video của Case 6.")

# 4. TÌM FILE METADATA.CSV GỐC
meta_matches = list(INPUT_BASE.rglob("metadata.csv"))
if not meta_matches:
    raise FileNotFoundError(f"Không tìm thấy file metadata.csv trong {INPUT_BASE}")
source_meta_file = meta_matches[0]
print(f"\\n[+] Tìm thấy metadata.csv tại: {source_meta_file}")

# 5. TÌM FILE SPLIT_METADATA.CSV
print("\\n[*] Đang tìm file split_metadata.csv...")
split_meta_matches = list(INPUT_BASE.rglob("split_metadata*.csv"))
source_split_meta_file = split_meta_matches[0] if split_meta_matches else None

if source_split_meta_file:
    print(f"[+] Đã tìm thấy split_metadata.csv tại: {source_split_meta_file}")
else:
    print("[!] Chưa tìm thấy split_metadata.csv từ input, notebook sẽ tự sinh theo phân chia chuẩn!")""")

# ==============================================================================
# 3. Cell 2: Dọn dẹp & Khởi tạo cấu trúc đích trong /kaggle/working
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 2: KHỞI TẠO CẤU TRÚC THƯ MỤC ĐÍCH SẠCH TRONG WORKING DIRECTORY
# ==============================================================================
TARGET_CROP = WORKING_DIR / "crop_regions"
TARGET_VIDEO = WORKING_DIR / "video"
TARGET_NORMAL = TARGET_VIDEO / "normal"
TARGET_ANOMALY = TARGET_VIDEO / "anomaly"
TARGET_FIBER = TARGET_ANOMALY / "fiber_objects"

# Cấu trúc dataset đã chia train / val / test
TARGET_DATASET = WORKING_DIR / "dataset"
DATASET_DIRS = [
    TARGET_DATASET / "train" / "normal",
    TARGET_DATASET / "val" / "normal",
    TARGET_DATASET / "val" / "abnormal",
    TARGET_DATASET / "test" / "normal",
    TARGET_DATASET / "test" / "abnormal",
]

# Tạo các thư mục đích
all_dirs = [TARGET_CROP, TARGET_VIDEO, TARGET_NORMAL, TARGET_ANOMALY, TARGET_FIBER] + DATASET_DIRS
for d in all_dirs:
    d.mkdir(parents=True, exist_ok=True)

print("[+] Đã tạo sẵn khung thư mục đích trong Working:")
print(f"    - {TARGET_CROP}")
print(f"    - {TARGET_VIDEO}")
print(f"    - {TARGET_DATASET} (train, val, test)")""")

# ==============================================================================
# 4. Cell 3: Xử lý gỡ lồng thư mục CROP_REGIONS
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 3: GỠ LỒNG CROP_REGIONS (Sao chép trực tiếp vào /kaggle/working/crop_regions)
# ==============================================================================
crop_categories = [d for d in source_crop_dir.iterdir() if d.is_dir()]
print(f"[*] Bắt đầu sao chép {len(crop_categories)} danh mục crop_regions:")

copied_crop_count = 0
for cat_dir in crop_categories:
    dst_cat_dir = TARGET_CROP / cat_dir.name
    dst_cat_dir.mkdir(parents=True, exist_ok=True)
    
    for file_path in cat_dir.iterdir():
        if file_path.is_file():
            dst_file = dst_cat_dir / file_path.name
            shutil.copy2(file_path, dst_file)
            copied_crop_count += 1
            
    print(f"    ✓ Đã copy {cat_dir.name} -> {dst_cat_dir.name}")

print(f"\\n--> Hoàn thành copy {copied_crop_count} files crop_regions vào {TARGET_CROP}")""")

# ==============================================================================
# 5. Cell 4: Xử lý gỡ lồng thư mục VIDEO (video/video -> video)
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 4: GỠ LỒNG THƯ MỤC VIDEO (Sao chép trực tiếp Normal & Anomaly)
# ==============================================================================
# 1. Sao chép nhóm Normal
src_normal = source_video_dir / "normal"
if src_normal.exists():
    for cat_dir in sorted(src_normal.iterdir()):
        if cat_dir.is_dir():
            dst_cat = TARGET_NORMAL / cat_dir.name
            dst_cat.mkdir(parents=True, exist_ok=True)
            files = list(cat_dir.glob("*.MOV")) + list(cat_dir.glob("*.mp4"))
            print(f"[*] Copying Normal: {cat_dir.name} ({len(files)} videos)...")
            for f in tqdm(files, desc=f"Normal/{cat_dir.name}", leave=False):
                shutil.copy2(f, dst_cat / f.name)

# 2. Sao chép nhóm Anomaly hiện có
src_anomaly = source_video_dir / "anomaly"
if src_anomaly.exists():
    for cat_dir in sorted(src_anomaly.iterdir()):
        if cat_dir.is_dir():
            dst_cat = TARGET_ANOMALY / cat_dir.name
            dst_cat.mkdir(parents=True, exist_ok=True)
            files = list(cat_dir.glob("*.MOV")) + list(cat_dir.glob("*.mp4"))
            print(f"[*] Copying Anomaly: {cat_dir.name} ({len(files)} videos)...")
            for f in tqdm(files, desc=f"Anomaly/{cat_dir.name}", leave=False):
                shutil.copy2(f, dst_cat / f.name)

# 3. Sao chép README.md nếu có
src_readme = source_video_dir / "README.md"
if not src_readme.exists():
    readme_matches = list(INPUT_BASE.rglob("README.md"))
    if readme_matches:
        src_readme = readme_matches[0]

if src_readme and src_readme.exists():
    shutil.copy2(src_readme, TARGET_VIDEO / "README.md")
    print(f"[+] Đã copy {src_readme.name} -> {TARGET_VIDEO / 'README.md'}")

print("--> Hoàn thành sao chép nhóm video chuẩn!")""")

# ==============================================================================
# 6. Cell 5: Xử lý CASE 6 -> video/anomaly/fiber_objects
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 5: XỬ LÝ CASE 6 -> ĐỒNG BỘ VÀO video/anomaly/fiber_objects
# ==============================================================================
case_6_sizes = {}

print(f"[*] Bắt đầu chuyển 5 video Case 6 vào {TARGET_FIBER}:")
for fname in case_6_filenames:
    if fname in case_6_files_found:
        src_file = case_6_files_found[fname]
        dst_file = TARGET_FIBER / fname
        size_mb = src_file.stat().st_size / (1024 * 1024)
        print(f"    Copying {fname} ({size_mb:.2f} MB) -> fiber_objects/{fname}")
        shutil.copy2(src_file, dst_file)
        case_6_sizes[fname] = round(size_mb, 2)
    else:
        print(f"    [!] CẢNH BÁO: Không tìm thấy file {fname}!")

print(f"--> Đã chuyển thành công {len(case_6_sizes)} video Case 6 vào {TARGET_FIBER}")""")

# ==============================================================================
# 7. Cell 6: Cập nhật & Đồng bộ METADATA.CSV
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 6: CẬP NHẬT & ĐỒNG BỘ HOÀN TOÀN METADATA.CSV
# ==============================================================================
print(f"[+] Đọc metadata gốc từ: {source_meta_file}")
df_meta = pd.read_csv(source_meta_file)
print(f"[*] Số dòng metadata hiện tại: {len(df_meta)}")

# Xác định ID bắt đầu tiếp theo
last_id_num = 34
try:
    last_row_id = df_meta["video_id"].iloc[-1]
    last_id_num = int(last_row_id.split("_")[-1])
except Exception:
    last_id_num = len(df_meta)

new_records = []
for i, fname in enumerate(case_6_filenames, start=last_id_num + 1):
    if fname in df_meta["file_name"].values:
        print(f"    [-] File {fname} đã tồn tại trong metadata, bỏ qua.")
        continue
        
    fsize = case_6_sizes.get(fname, 0.0)
    if fsize == 0.0 and (TARGET_FIBER / fname).exists():
        fsize = round((TARGET_FIBER / fname).stat().st_size / (1024 * 1024), 2)
        
    new_records.append({
        "video_id": f"VID_CASE_6_{i:03d}",
        "file_name": fname,
        "relative_path": f"anomaly/fiber_objects/{fname}",
        "case_id": "case_6",
        "label": "anomaly",
        "object_type": "fiber",
        "object_count": 1,
        "lighting": "ambient",
        "file_size_mb": fsize,
        "note": "Dị vật dạng sợi tóc / chỉ (Fiber objects)"
    })

if new_records:
    df_new = pd.DataFrame(new_records)
    df_meta_updated = pd.concat([df_meta, df_new], ignore_index=True)
    print(f"[+] Đã bổ sung thêm {len(new_records)} dòng cho Case 6 vào metadata.")
else:
    df_meta_updated = df_meta.copy()
    print("[*] Metadata đã đầy đủ các video của Case 6.")

# Lưu metadata vào cả 2 vị trí: trong folder video và ở root working
dst_meta_video = TARGET_VIDEO / "metadata.csv"
dst_meta_root = WORKING_DIR / "metadata.csv"

df_meta_updated.to_csv(dst_meta_video, index=False)
df_meta_updated.to_csv(dst_meta_root, index=False)

print(f"[+] Đã ghi metadata cập nhật tại: {dst_meta_video}")
print(f"[*] Tổng số video trong metadata mới: {len(df_meta_updated)}")""")

# ==============================================================================
# 8. Cell 7: PHÂN CHIA DATASET (TRAIN / VAL / TEST) & CẬP NHẬT SPLIT_METADATA.CSV
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 7: TẠO CẤU TRÚC DATASET (TRAIN / VAL / TEST) & ĐỒNG BỘ SPLIT_METADATA.CSV
# ==============================================================================
print("[*] Bắt đầu xây dựng cấu trúc dataset/ (train, val, test)...")

# 1. Đọc hoặc Khởi tạo bảng phân chia
if source_split_meta_file and Path(source_split_meta_file).exists():
    print(f"[+] Sử dụng split_metadata từ: {source_split_meta_file}")
    df_split = pd.read_csv(source_split_meta_file)
else:
    print("[*] Tạo phân chia mới từ metadata_updated...")
    df_split = df_meta_updated.copy()
    split_map = {}
    for case_id, group in df_split.groupby("case_id"):
        fns = group["file_name"].tolist()
        lbl = group["label"].iloc[0]
        if lbl == "normal":
            if case_id == "case_3_1":
                for fn in fns[:3]: split_map[fn] = "train"
                split_map[fns[3]] = "val"
                split_map[fns[4]] = "test"
            elif case_id in ["case_3_2", "case_4"]:
                split_map[fns[0]] = "train"
                split_map[fns[1]] = "val"
                split_map[fns[2]] = "test"
        else:
            if case_id == "case_1":
                for fn in fns[:4]: split_map[fn] = "val"
                for fn in fns[4:]: split_map[fn] = "test"
            elif case_id == "case_2":
                split_map[fns[0]] = "val"
                for fn in fns[1:]: split_map[fn] = "test"
            elif case_id in ["case_5_1", "case_5_2", "case_6"]:
                for fn in fns[:2]: split_map[fn] = "val"
                for fn in fns[2:]: split_map[fn] = "test"
    df_split["split"] = df_split["file_name"].map(split_map)
    df_split["folder_label"] = df_split["label"].apply(lambda x: "normal" if x == "normal" else "abnormal")

# 2. Đảm bảo 5 video của Case 6 có mặt trong df_split
# Quy tắc chuẩn cho 5 video anomaly (như case_5_1, case_5_2): 2 video vào val, 3 video vào test
case_6_split_assignment = {
    "IMG_0762.MOV": "val",
    "IMG_0763.MOV": "val",
    "IMG_0764.MOV": "test",
    "IMG_0767.MOV": "test",
    "IMG_0768.MOV": "test",
}

new_split_rows = []
for fname, sp in case_6_split_assignment.items():
    if fname not in df_split["file_name"].values:
        row_info = df_meta_updated[df_meta_updated["file_name"] == fname]
        if not row_info.empty:
            r = row_info.iloc[0].to_dict()
            r["split"] = sp
            r["folder_label"] = "abnormal"
            r["dataset_path"] = f"dataset/{sp}/abnormal/{fname}"
            new_split_rows.append(r)
            print(f"    [+] Bổ sung Case 6 vào split_metadata: {fname} -> {sp}/abnormal")

if new_split_rows:
    df_split = pd.concat([df_split, pd.DataFrame(new_split_rows)], ignore_index=True)

# 3. Chuẩn hóa đường dẫn dataset_path (dùng slash / theo chuẩn Linux)
dataset_paths = []
linked_count = 0
copied_count = 0

print("\\n[*] Đang liên kết / sao chép video vào các thư mục train, val, test...")
for idx, row in tqdm(df_split.iterrows(), total=len(df_split), desc="Building dataset splits"):
    fname = row["file_name"]
    split = row["split"]
    folder_label = row["folder_label"]
    
    # Nguồn file video chuẩn đã có trong TARGET_VIDEO
    src_video = TARGET_VIDEO / row["relative_path"]
    dst_folder = TARGET_DATASET / split / folder_label
    dst_path = dst_folder / fname
    rel_dataset_path = f"dataset/{split}/{folder_label}/{fname}"
    dataset_paths.append(rel_dataset_path)
    
    if dst_path.exists():
        continue
        
    # Thử hard link trước (tức thì, 0MB phụ trội trên Linux)
    try:
        os.link(src_video, dst_path)
        linked_count += 1
    except Exception:
        # Nếu khác phân vùng thì fallback copy
        shutil.copy2(src_video, dst_path)
        copied_count += 1

df_split["dataset_path"] = dataset_paths

# 4. Lưu split_metadata.csv vào thư mục dataset và root working
split_meta_dst = TARGET_DATASET / "split_metadata.csv"
df_split.to_csv(split_meta_dst, index=False)
df_split.to_csv(WORKING_DIR / "split_metadata.csv", index=False)

print(f"\\n[✓] Đã tạo xong tập dataset: {linked_count} hardlinks, {copied_count} copies")
print(f"[+] File split_metadata đã lưu tại: {split_meta_dst}")

# 5. Thống kê phân bố tập dữ liệu
print(\"\\n--- BẢNG PHÂN PHỐI SỐ LƯỢNG VIDEO (SPLIT vs NHÃN) ---\")
crosstab = pd.crosstab(df_split["split"], df_split["folder_label"], margins=True)
print(crosstab)""")

# ==============================================================================
# 9. Cell 8: Cập nhật README.md với thông số đầy đủ
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 8: CẬP NHẬT ĐẶC TẢ TẬP DỮ LIỆU (README.md)
# ==============================================================================
readme_target = TARGET_VIDEO / "README.md"
readme_dataset_target = TARGET_DATASET / "README.md"

total_videos = len(df_meta_updated)
normal_count = len(df_meta_updated[df_meta_updated["label"] == "normal"])
anomaly_count = len(df_meta_updated[df_meta_updated["label"] == "anomaly"])
total_mb = df_meta_updated["file_size_mb"].sum()

readme_content = f\"\"\"# 📹 Đặc tả Dữ liệu Video Thô & Phân Chia Huấn Luyện (NCKH 2026)

Tài liệu mô tả chi tiết các kịch bản thực nghiệm, cấu trúc video thô và tập phân chia train/val/test phục vụ đề tài: **Nhận diện & Phân tích Động học Dị vật trong Chai Nước**.

---

## 📊 Tổng quan Tập Dữ liệu (Dataset Summary)

- **Tổng số video:** {total_videos} videos
- **Tổng dung lượng:** ~{total_mb / 1024:.2f} GB ({total_mb:.1f} MB)
- **Định dạng file:** QuickTime Movie (`.MOV`), H.264 / HEVC
- **Phân loại nhị phân chính:**
  - 🟢 **Normal (Bình thường / Không dị vật):** {normal_count} videos ({normal_count / total_videos * 100:.1f}%)
  - 🔴 **Anomaly / Abnormal (Bất thường / Có dị vật):** {anomaly_count} videos ({anomaly_count / total_videos * 100:.1f}%)

---

## 🏗️ Cấu trúc Phân Chia Thử Nghiệm (`dataset/`)

Tập dữ liệu được phân chia ở cấp độ video (Bottle / Session level) để tránh rò rỉ khung hình:
- **Train (Chỉ Normal):** 5 videos (`clean_backlight`: 3, `clean_reflection`: 1, `shadow_bubble`: 1)
- **Val:** 3 Normal, 11 Abnormal (bao gồm 2 video sợi của Case 6)
- **Test:** 3 Normal, 17 Abnormal (bao gồm 3 video sợi của Case 6)

| Split | Normal | Abnormal | Tổng cộng |
| :--- | :---: | :---: | :---: |
| **Train** | 5 | 0 | 5 |
| **Val** | 3 | 11 | 14 |
| **Test** | 3 | 17 | 20 |
| **Tổng cộng** | **11** | **28** | **39** |

---

## 📁 Chi tiết Kịch bản Dị vật

1. `multi_plastic_nylon_black` (10 videos): 4 val, 6 test
2. `multi_paper_glass_beads` (3 videos): 1 val, 2 test
3. `single_paper` (5 videos): 2 val, 3 test
4. `single_plastic` (5 videos): 2 val, 3 test
5. `fiber_objects` (Case 6 - 5 videos): 2 val, 3 test (`IMG_0762` – `IMG_0768`)
\"\"\"

for r_path in [readme_target, readme_dataset_target, WORKING_DIR / "README.md"]:
    with open(r_path, "w", encoding="utf-8") as f:
        f.write(readme_content)

print("[+] Đã cập nhật README.md cho cả video/ và dataset/!")""")

# ==============================================================================
# 10. Cell 9: Kiểm tra Toàn diện Tính Toàn Vẹn (Integrity Check)
# ==============================================================================
add_code("""# ==============================================================================
# BƯỚC 9: KIỂM TRA TOÀN DIỆN TÍNH TOÀN VẸN CỦA TẤT CẢ FILE
# ==============================================================================
print(\"=\" * 68)
print(\"            BÁO CÁO KIỂM ĐỊNH TOÀN DIỆN CỦA DATASET MỚI\")
print(\"=\" * 68)

# 1. Kiểm tra video/
missing_raw = []
for _, r in df_meta_updated.iterrows():
    p = TARGET_VIDEO / r["relative_path"]
    if not p.exists():
        missing_raw.append(r["file_name"])

# 2. Kiểm tra dataset/
missing_splits = []
for _, r in df_split.iterrows():
    p = WORKING_DIR / r["dataset_path"]
    if not p.exists():
        missing_splits.append(r["dataset_path"])

if not missing_raw and not missing_splits:
    print(\"[✓] TOÀN VẸN 100%: Tất cả 39 video đều tồn tại chính xác ở cả video/ và dataset/!\")
else:
    if missing_raw: print(f\"[X] Thiếu trong video/: {missing_raw}\")
    if missing_splits: print(f\"[X] Thiếu trong dataset/: {missing_splits}\")

# 3. Thống kê file trong từng folder dataset
print(\"\\n--- Số lượng file trong các thư mục dataset/ ---\")
for sp in [\"train\", \"val\", \"test\"]:
    for lbl in [\"normal\", \"abnormal\"]:
        folder = TARGET_DATASET / sp / lbl
        if folder.exists():
            cnt = len(list(folder.glob(\"*.MOV\")) + list(folder.glob(\"*.mp4\")))
            print(f\"    - dataset/{sp}/{lbl:<10}: {cnt} videos\")

# 4. Kiểm tra crop_regions
print(\"\\n--- Bounding Box Crop Regions ---\")
for cf in sorted([d.name for d in TARGET_CROP.iterdir() if d.is_dir()]):
    json_path = TARGET_CROP / cf / \"crop_regions.json\"
    status = \"✓ OK\" if json_path.exists() else \"X Thiếu JSON\"
    print(f\"    - crop_regions/{cf:<28}: {status}\")

print(\"=\" * 68)
print(f\"[✓] HOÀN TẤT TÁI CẤU TRÚC: Thư mục đích đã sẵn sàng tại: {WORKING_DIR}\")
print(\"=\" * 68)""")

# ==============================================================================
# 11. Cell 10: Hướng dẫn Tạo Dataset Mới trên Kaggle (UI)
# ==============================================================================
add_md("""## 🚀 Hướng dẫn Tạo Kaggle Dataset Mới từ Output này

Sau khi chạy xong các cell trên, dữ liệu đã nằm gọn gàng trong `/kaggle/working/`. Bạn có thể biến nó thành một Dataset mới trên Kaggle:

---

### 👉 Cách Tạo trực tiếp qua giao diện Kaggle UI:
1. Trên thanh công cụ Notebook Kaggle phía trên bên phải, nhấn nút **"Save Version"**.
2. Chọn **"Quick Save"** (hoặc "Save & Run All (Commit)").
3. Sau khi lưu thành công, mở phiên bản vừa lưu ở chế độ xem (**Viewer**).
4. Kéo xuống mục **"Output"** ở tab bên phải:
   - Bạn sẽ thấy đầy đủ 3 thư mục: `crop_regions`, `dataset`, `video` cùng các file `metadata.csv`, `split_metadata.csv`.
   - Nhấn vào nút dấu ba chấm **`...`** (hoặc nút **"Create Dataset"** / **"New Dataset"**).
5. Nhập tên Dataset mới (ví dụ: `water-bottle-defect-clean-dataset`) và bấm **Create**.
6. Kaggle sẽ tự động đóng gói toàn bộ output thành Dataset sạch, sẵn sàng nạp trực tiếp vào Notebook huấn luyện PatchCore!""")

# Output path
output_file = Path("notebooks/03_restructure_kaggle_dataset.ipynb")
output_file.parent.mkdir(parents=True, exist_ok=True)
with open(output_file, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1, ensure_ascii=False)

print(f"[+] Successfully generated {output_file} with {len(notebook['cells'])} cells!")
