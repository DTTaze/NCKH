"""
Mô-đun chứa các kiến trúc mô hình AI/CV phát hiện vật thể lạ trong chai nước.
"""

try:
    from .baseline_resnet import ResNetMemoryBank
    from .spatio_temporal_vad import SpatioTemporalVAD
except ImportError:
    ResNetMemoryBank = None
    SpatioTemporalVAD = None

from .motion_tracker import BottleMotionTracker
from .frame_diff import FrameDifferenceDetector
from .optical_flow import OpticalFlowAnomalyDetector
from .kinematic_detector import KinematicOpticalFlowDetector, CandidateBlob, MotionTrack

__all__ = [
    "ResNetMemoryBank",
    "BottleMotionTracker",
    "SpatioTemporalVAD",
    "FrameDifferenceDetector",
    "OpticalFlowAnomalyDetector",
    "KinematicOpticalFlowDetector",
    "CandidateBlob",
    "MotionTrack",
]
