"""
Mô-đun nạp và chuẩn hóa vùng quan sát (ROI Registration) dựa trên crop_regions.json.

Hỗ trợ tự động định vị tọa độ cắt chai từ thư mục data/crop_regions,
cắt vùng chai nước và căn chỉnh (registration) về kích thước chuẩn.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np


def find_crop_config_for_video(
    video_path: Union[str, Path],
    crop_root: Union[str, Path] = "data/stationary_swirl/annotations/crop_regions"
) -> Tuple[Optional[Path], Optional[Dict[str, Any]]]:
    """
    Tự động tìm kiếm file crop_regions.json phù hợp với video_path.
    
    Args:
        video_path: Đường dẫn tới video (ví dụ: data/stationary_swirl/raw/normal/shadow_bubble/IMG_0736.MOV)
        crop_root: Thư mục chứa các cấu hình crop (mặc định data/stationary_swirl/annotations/crop_regions)

    Returns:
        Tuple (path_to_json, roi_dict) nếu tìm thấy, ngược lại (None, None).
    """
    video_path = Path(video_path)
    video_name = video_path.name
    category_name = video_path.parent.name
    crop_root = Path(crop_root)

    if not crop_root.exists():
        for candidate in [
            Path(crop_root),
            Path.cwd() / crop_root,
            Path.cwd().parent / crop_root,
            Path(__file__).resolve().parent.parent.parent / crop_root,
            Path("data/stationary_swirl/annotations/crop_regions"),
            video_path.parent.parent.parent / "annotations" / "crop_regions",
            video_path.parent.parent / "annotations" / "crop_regions",
            Path("data/annotations/crop_regions"),
            Path("data/crop_regions"),
        ]:
            if candidate.exists():
                crop_root = candidate
                break

    # 1. Kiểm tra thư mục cùng tên category trước (ví dụ data/crop_regions/shadow_bubble/crop_regions.json)
    category_crop_file = crop_root / category_name / "crop_regions.json"
    if category_crop_file.exists():
        try:
            with open(category_crop_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            if video_name in data:
                return category_crop_file, data[video_name]
        except Exception:
            pass

    # 2. Tìm kiếm trong tất cả file *.json trong crop_root
    if crop_root.exists():
        for json_file in crop_root.rglob("*.json"):
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if video_name in data:
                    return json_file, data[video_name]
            except Exception:
                continue

    return None, None


def load_crop_region(
    video_path: Union[str, Path],
    crop_config_path: Optional[Union[str, Path]] = None,
    crop_root: Union[str, Path] = "data/stationary_swirl/annotations/crop_regions"
) -> Dict[str, Any]:
    """
    Nạp ROI dict cho video cụ thể.
    """
    video_path = Path(video_path)
    video_name = video_path.name

    if crop_config_path is not None and Path(crop_config_path).exists():
        with open(crop_config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if video_name in data:
            return data[video_name]
        # Nếu json chỉ chứa 1 key hoặc chính nó là ROI
        if "x" in data and "y" in data:
            return data

    json_file, roi = find_crop_config_for_video(video_path, crop_root=crop_root)
    if roi is not None:
        return roi

    raise FileNotFoundError(
        f"Không tìm thấy cấu hình crop_regions cho video: {video_name} trong {crop_root}"
    )


def crop_registered_frame(
    frame: np.ndarray,
    roi: Dict[str, Any],
    target_size: Optional[Tuple[int, int]] = (360, 720)
) -> np.ndarray:
    """
    Cắt vùng thân chai theo tọa độ ROI và resize về kích thước chuẩn hóa (Registered Frame).

    Args:
        frame: Khung hình gốc từ camera (H, W, C)
        roi: Dict chứa {'x', 'y', 'width', 'height'}
        target_size: (target_width, target_height) để đăng ký không gian đồng nhất.
                     Nếu None, giữ nguyên kích thước cắt gốc.

    Returns:
        numpy.ndarray của frame đã đăng ký.
    """
    x = int(roi["x"])
    y = int(roi["y"])
    w = int(roi["width"])
    h = int(roi["height"])

    frame_h, frame_w = frame.shape[:2]
    # Cắt an toàn không vượt quá biên
    x1 = max(0, min(x, frame_w - 1))
    y1 = max(0, min(y, frame_h - 1))
    x2 = max(x1 + 1, min(x + w, frame_w))
    y2 = max(y1 + 1, min(y + h, frame_h))

    cropped = frame[y1:y2, x1:x2]

    if target_size is not None:
        target_w, target_h = target_size
        if (cropped.shape[1], cropped.shape[0]) != (target_w, target_h):
            cropped = cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    return cropped


def read_registered_frames(
    video_path: Union[str, Path],
    crop_config_path: Optional[Union[str, Path]] = None,
    crop_root: Union[str, Path] = "data/stationary_swirl/annotations/crop_regions",
    max_frames: int = 0,
    target_size: Optional[Tuple[int, int]] = (360, 720),
    start_frame: int = 0,
    frame_step: int = 1,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """
    Đọc video và trích xuất chuỗi Registered Frames đã cắt theo crop_regions.

    Args:
        video_path: Đường dẫn video
        crop_config_path: Đường dẫn cụ thể tới crop_regions.json (nếu có)
        crop_root: Thư mục chứa cấu hình crop_regions
        max_frames: Số lượng frame tối đa cần lấy (0 = toàn bộ video)
        target_size: (width, height) chuẩn hóa không gian
        start_frame: Frame bắt đầu đọc (bỏ qua frame rung lắc ban đầu)
        frame_step: Bước nhảy frame (stride)

    Returns:
        (frames, metadata): Danh sách các frame np.ndarray và metadata video.
    """
    video_path = Path(video_path)
    roi = load_crop_region(video_path, crop_config_path=crop_config_path, crop_root=crop_root)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Không thể mở file video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frames: List[np.ndarray] = []
    curr_idx = start_frame

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if (curr_idx - start_frame) % frame_step == 0:
            reg_frame = crop_registered_frame(frame, roi, target_size=target_size)
            frames.append(reg_frame)
            if max_frames > 0 and len(frames) >= max_frames:
                break

        curr_idx += 1

    cap.release()

    if len(frames) == 0:
        raise ValueError(f"Không trích xuất được frame nào từ {video_path}")

    metadata = {
        "video_path": str(video_path),
        "video_name": video_path.name,
        "fps": fps,
        "total_video_frames": total_frames,
        "extracted_frames": len(frames),
        "roi": roi,
        "registered_shape": frames[0].shape,
    }

    return frames, metadata
