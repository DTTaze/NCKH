"""
Script phân chia tập dữ liệu video từ data/raw/video sang cấu trúc chuẩn:
dataset/
├── train/
│   └── normal/
├── val/
│   ├── normal/
│   └── abnormal/
└── test/
    ├── normal/
    └── abnormal/

Nguyên tắc:
- Phân chia ở cấp độ Video / Session / Bottle (tuyệt đối không leak frame).
- Nhóm Normal (11 videos): train (5), val (3), test (3) bao gồm cả backlight, reflection, bubble.
- Nhóm Abnormal (23 videos): val (9), test (14) trải đều qua các loại dị vật.
- Sử dụng NTFS hard link (os.link) trên cùng ổ đĩa D: để không tốn thêm dung lượng.
"""

import os
import sys
import shutil
from pathlib import Path
from typing import Dict
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def create_dataset_splits(
    metadata_path: str = "data/stationary_swirl/raw/metadata.csv",
    output_dir: str = "data/stationary_swirl/splits",
    raw_video_dir: str = "data/stationary_swirl/raw",
    use_hardlink: bool = True,
) -> pd.DataFrame:
    metadata_path = Path(metadata_path)
    output_dir = Path(output_dir)
    raw_video_dir = Path(raw_video_dir)

    if not metadata_path.exists():
        for cand_meta in [
            Path("data/raw/video/metadata.csv"),
            Path("data/stationary_swirl/raw/metadata.csv"),
        ]:
            if cand_meta.exists():
                metadata_path = cand_meta
                break
        if not metadata_path.exists():
            raise FileNotFoundError(f"Không tìm thấy metadata tại {metadata_path}")

    if not raw_video_dir.exists():
        cand_raw = Path("data/raw/video")
        if cand_raw.exists():
            raw_video_dir = cand_raw

    df = pd.read_csv(metadata_path)

    # Khởi tạo danh sách phân chia
    # Normal: 11 videos
    #   case_3_1 (backlight, 5 videos): train (3), val (1), test (1)
    #   case_3_2 (reflection, 3 videos): train (1), val (1), test (1)
    #   case_4 (shadow_bubble, 3 videos): train (1), val (1), test (1)
    # Abnormal: 23 videos
    #   case_1 (multi_plastic_nylon_black, 10 videos): val (4), test (6)
    #   case_2 (multi_paper_glass_beads, 3 videos): val (1), test (2)
    #   case_5_1 (single_paper, 5 videos): val (2), test (3)
    #   case_5_2 (single_plastic, 5 videos): val (2), test (3)

    split_map: Dict[str, str] = {}

    for case_id, group in df.groupby("case_id"):
        filenames = group["file_name"].tolist()
        label = group["label"].iloc[0]

        if label == "normal":
            if case_id == "case_3_1":
                # 5 videos
                for fn in filenames[:3]:
                    split_map[fn] = "train"
                split_map[filenames[3]] = "val"
                split_map[filenames[4]] = "test"
            elif case_id in ["case_3_2", "case_4"]:
                # 3 videos each
                split_map[filenames[0]] = "train"
                split_map[filenames[1]] = "val"
                split_map[filenames[2]] = "test"
        else:  # anomaly -> abnormal
            if case_id == "case_1":
                # 10 videos: 4 val, 6 test
                for fn in filenames[:4]:
                    split_map[fn] = "val"
                for fn in filenames[4:]:
                    split_map[fn] = "test"
            elif case_id == "case_2":
                # 3 videos: 1 val, 2 test
                split_map[filenames[0]] = "val"
                for fn in filenames[1:]:
                    split_map[fn] = "test"
            elif case_id in ["case_5_1", "case_5_2"]:
                # 5 videos each: 2 val, 3 test
                for fn in filenames[:2]:
                    split_map[fn] = "val"
                for fn in filenames[2:]:
                    split_map[fn] = "test"

    df["split"] = df["file_name"].map(split_map)
    # Chuẩn hóa nhãn thư mục: normal giữ nguyên, anomaly -> abnormal
    df["folder_label"] = df["label"].apply(lambda x: "normal" if x == "normal" else "abnormal")

    # Tạo các thư mục đích
    dirs_to_create = [
        output_dir / "train" / "normal",
        output_dir / "val" / "normal",
        output_dir / "val" / "abnormal",
        output_dir / "test" / "normal",
        output_dir / "test" / "abnormal",
    ]
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)

    destination_paths = []
    for _, row in df.iterrows():
        src_path = raw_video_dir / row["relative_path"]
        split = row["split"]
        folder_label = row["folder_label"]
        dst_folder = output_dir / split / folder_label
        dst_path = dst_folder / row["file_name"]

        # Nếu file đích đã tồn tại thì bỏ qua
        if dst_path.exists():
            destination_paths.append(str(dst_path.relative_to(output_dir.parent)))
            continue

        if use_hardlink:
            try:
                os.link(src_path, dst_path)
            except Exception:
                shutil.copy2(src_path, dst_path)
        else:
            shutil.copy2(src_path, dst_path)

        destination_paths.append(str(dst_path.relative_to(output_dir.parent)))

    df["dataset_path"] = destination_paths

    # Lưu metadata của split
    metadata_out_path = output_dir / "split_metadata.csv"
    df.to_csv(metadata_out_path, index=False, encoding="utf-8")

    # Lưu bản sao tập trung trong data/annotations/
    annotations_split_path = Path("data/annotations/split_metadata.csv")
    if annotations_split_path.parent.exists():
        df.to_csv(annotations_split_path, index=False, encoding="utf-8")

    print("=== HOÀN TẤT PHÂN CHIA TẬP DỮ LIỆU ===")
    print(f"Tổng số videos: {len(df)}")
    print("Thống kê số lượng file theo split và nhãn:")
    print(pd.crosstab(df["split"], df["folder_label"], margins=True))
    print(f"\nMetadata đã lưu tại: {metadata_out_path}")
    if annotations_split_path.exists():
        print(f"Metadata tập trung tại: {annotations_split_path}")

    return df


if __name__ == "__main__":
    create_dataset_splits()
