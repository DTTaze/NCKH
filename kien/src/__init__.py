"""
Baseline foreign object detection package.
"""

from .bottle_detector import BottleDetector, build_background
from .liquid_mask import crop_bottle_roi, create_liquid_mask, map_defect_box_to_frame
from .baseline_cv import build_normal_template, compute_anomaly_map, localize_foreign_objects
from .temporal_tracker import TemporalAnomalyTracker
from .pipeline import BaselinePipeline
from .padim import PaDiM
from .dl_pipeline import DeepLearningPipeline

__all__ = [
    "BottleDetector",
    "build_background",
    "crop_bottle_roi",
    "create_liquid_mask",
    "map_defect_box_to_frame",
    "build_normal_template",
    "compute_anomaly_map",
    "localize_foreign_objects",
    "TemporalAnomalyTracker",
    "BaselinePipeline",
    "PaDiM",
    "DeepLearningPipeline",
]
