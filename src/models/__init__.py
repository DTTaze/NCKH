"""
Mô-đun chứa các kiến trúc mô hình AI/CV phát hiện vật thể lạ trong chai nước.
"""

from .baseline_resnet import ResNetMemoryBank
from .motion_tracker import BottleMotionTracker
from .spatio_temporal_vad import SpatioTemporalVAD

__all__ = ["ResNetMemoryBank", "BottleMotionTracker", "SpatioTemporalVAD"]
