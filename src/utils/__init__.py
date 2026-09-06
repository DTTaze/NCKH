"""
Thư viện tiện ích: đánh giá độ chính xác, vẽ biểu đồ khoa học và ghi log.
"""

from .metrics import compute_classification_metrics, compute_auc_score
from .logger import setup_logger

try:
    from .visualizer import plot_trajectory_and_speed, render_hud_frame
    HAS_VISUALIZER = True
except ImportError:
    HAS_VISUALIZER = False

__all__ = [
    "compute_classification_metrics",
    "compute_auc_score",
    "setup_logger"
]
if HAS_VISUALIZER:
    __all__.extend(["plot_trajectory_and_speed", "render_hud_frame"])

