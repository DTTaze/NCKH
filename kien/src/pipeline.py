"""
End-to-end Baseline Pipeline for Foreign Object Detection in Moving Bottles.
Integrates Bottle Detection, Alignment, Liquid Masking, CV Difference, Localization,
and Temporal Consistency.
"""

from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import cv2
import numpy as np

from .bottle_detector import BottleDetector, build_background
from .liquid_mask import (
    crop_bottle_roi,
    create_liquid_mask,
    map_defect_box_to_frame,
    TARGET_SIZE,
)
from .baseline_cv import (
    build_normal_template,
    compute_anomaly_map,
    localize_foreign_objects,
)
from .temporal_tracker import TemporalAnomalyTracker


class BaselinePipeline:
    """
    Complete non-deep learning baseline pipeline.
    Produces Deliverable JSON:
    {
        "is_foreign_object": true/false,
        "confidence": float,
        "bbox": [x1, y1, x2, y2]
    }
    """

    def __init__(
        self,
        normal_video_path: Path,
        cache_dir: Optional[Path] = None,
        target_size: Tuple[int, int] = TARGET_SIZE,
        top_mask_ratio: float = 0.28,
        bottom_mask_ratio: float = 0.18,
        left_mask_ratio: float = 0.26,
        right_mask_ratio: float = 0.28,
        diff_threshold: int = 35,
        min_defect_area: int = 15,
        min_consecutive_frames: int = 3,
    ):
        self.normal_video_path = normal_video_path
        self.cache_dir = cache_dir or Path(__file__).resolve().parent.parent / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.target_size = target_size
        self.diff_threshold = diff_threshold
        self.min_defect_area = min_defect_area

        # 1. Initialize Liquid Mask
        self.liquid_mask = create_liquid_mask(
            target_size=self.target_size,
            top_ratio=top_mask_ratio,
            bottom_ratio=bottom_mask_ratio,
            left_ratio=left_mask_ratio,
            right_ratio=right_mask_ratio,
        )

        # 2. Build or Load Normal Template
        template_cache = self.cache_dir / f"normal_template_{normal_video_path.stem}.npy"
        self.normal_template = build_normal_template(
            normal_video_path=self.normal_video_path,
            sample_limit=25,
            target_size=self.target_size,
            cache_path=template_cache,
        )

        # 3. Initialize Temporal Tracker
        self.tracker = TemporalAnomalyTracker(
            min_consecutive_frames=min_consecutive_frames,
            iou_threshold=0.15,
            max_center_distance=40.0,
            max_missed_frames=2,
        )

        self.detector: Optional[BottleDetector] = None

    def setup_video(self, video_path: Path):
        """Prepare detector background for a specific target video."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        bg = build_background(video_path, sample_count=20, scale=0.5)
        self.detector = BottleDetector(w, h, bg)
        self.tracker.reset()

    def process_frame(
        self, frame: np.ndarray, frame_idx: int = 0
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Process a single frame.
        Returns:
            deliverable_json: {
                "is_foreign_object": bool,
                "confidence": float,
                "bbox": [x1, y1, x2, y2] (or None)
            }
            debug_info: dict containing intermediate images and data.
        """
        if self.detector is None:
            raise RuntimeError("Pipeline detector not initialized. Call setup_video first.")

        bottle_bbox, det_debug = self.detector.process(frame)

        if bottle_bbox is None:
            self.tracker.update([])
            deliverable = {
                "is_foreign_object": False,
                "confidence": 0.0,
                "bbox": None,
            }
            debug_info = {
                "has_bottle": False,
                "bottle_bbox": None,
                "aligned_bottle": None,
                "anomaly_map": None,
                "binary_map": None,
                "detections": [],
            }
            return deliverable, debug_info

        # 1. Crop and align bottle ROI
        aligned_bottle = crop_bottle_roi(frame, bottle_bbox, self.target_size)
        if aligned_bottle is None:
            self.tracker.update([])
            return {
                "is_foreign_object": False,
                "confidence": 0.0,
                "bbox": None,
            }, {
                "has_bottle": False,
                "bottle_bbox": bottle_bbox,
                "aligned_bottle": None,
                "anomaly_map": None,
                "binary_map": None,
                "detections": [],
            }

        # 2. Compute anomaly difference map
        anomaly_map = compute_anomaly_map(
            aligned_bottle,
            self.normal_template,
            liquid_mask=self.liquid_mask,
            blur_ksize=3,
        )

        # 3. Localize defect candidates
        detections, binary_map = localize_foreign_objects(
            anomaly_map,
            liquid_mask=self.liquid_mask,
            threshold=self.diff_threshold,
            min_area=self.min_defect_area,
            max_area=15000,
            morph_open=3,
            morph_close=5,
        )

        # 4. Temporal consistency tracking
        is_foreign, confirmed = self.tracker.update(detections)

        if is_foreign and confirmed is not None:
            # Map aligned bounding box back to original full frame coordinates
            orig_bbox = map_defect_box_to_frame(
                confirmed["bbox"], bottle_bbox, self.target_size
            )
            deliverable = {
                "is_foreign_object": True,
                "confidence": confirmed["confidence"],
                "bbox": orig_bbox,
            }
        else:
            deliverable = {
                "is_foreign_object": False,
                "confidence": 0.0,
                "bbox": None,
            }

        debug_info = {
            "has_bottle": True,
            "bottle_bbox": bottle_bbox,
            "aligned_bottle": aligned_bottle,
            "anomaly_map": anomaly_map,
            "binary_map": binary_map,
            "detections": detections,
            "confirmed_aligned_bbox": confirmed["bbox"] if confirmed else None,
        }

        return deliverable, debug_info
