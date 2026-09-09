"""
Mô-đun quản lý và xử lý dữ liệu ảnh/video cho bài toán phát hiện dị vật.
"""

from .dataset import WaterBottleDataset, VideoClipDataset
from .transforms import get_image_transforms, get_video_transforms
from .crop_loader import (
    find_crop_config_for_video,
    load_crop_region,
    crop_registered_frame,
    read_registered_frames,
)

__all__ = [
    "WaterBottleDataset",
    "VideoClipDataset",
    "get_image_transforms",
    "get_video_transforms",
    "find_crop_config_for_video",
    "load_crop_region",
    "crop_registered_frame",
    "read_registered_frames",
]

