"""
Deep Learning Pipeline for Foreign Object Detection in Liquid ROI (Phase 3 + Phase 4 + Phase 5).
Combines:
- BottleDetector (Motion Diff + Background Subtraction)
- Dynamic Liquid ROI extraction
- PaDiM (Unsupervised Patch Distribution Modeling on ResNet18)
- Localization via Anomaly Map thresholding & Morphological operations
- Temporal Consistency Tracking across consecutive frames
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
from typing import Dict, Any, Optional, Tuple, List
import cv2
import numpy as np
import torch

from .bottle_detector import BottleDetector, build_background
from .padim import PaDiM
from .temporal_tracker import TemporalAnomalyTracker


class DeepLearningPipeline:
    """
    End-to-end Deep Learning Anomaly Detection Pipeline using PaDiM.
    """

    def __init__(
        self,
        normal_video_path: Optional[Path] = None,
        cache_dir: Optional[Path] = None,
        device: str = "cpu",
        anomaly_threshold: float = 12.0,
        min_defect_area: int = 15,
        min_consecutive_frames: int = 3,
    ):
        self.normal_video_path = normal_video_path
        self.cache_dir = cache_dir or Path(__file__).resolve().parent.parent / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.anomaly_threshold = anomaly_threshold
        self.min_defect_area = min_defect_area

        # 1. Initialize PaDiM model
        self.padim = PaDiM(d_dim=100, img_size=(224, 224), device=device)

        # 2. Initialize Temporal Tracker
        self.tracker = TemporalAnomalyTracker(
            min_consecutive_frames=min_consecutive_frames,
            iou_threshold=0.15,
            max_center_distance=50.0,
            max_missed_frames=2,
        )

        self.detector: Optional[BottleDetector] = None
        self.model_loaded = False

    def train_on_liquid_images(self, normal_liquid_crops: List[np.ndarray], save_name: str = "padim_normal_stats.pt") -> Dict[str, Any]:
        """Fit PaDiM on a collection of normal liquid ROI crops."""
        print(f"Bắt đầu huấn luyện PaDiM trên {len(normal_liquid_crops)} mẫu chất lỏng bình thường...")
        stats = self.padim.fit(normal_liquid_crops)

        # Đánh giá threshold tự động dựa trên phân phối normal:
        # Score của normal thường < 8-10, chọn threshold = mean_score + 3 * std
        scores = []
        for img in normal_liquid_crops[:30]:
            sc, _ = self.padim.predict(img)
            scores.append(sc)
        if scores:
            mean_sc = float(np.mean(scores))
            std_sc = float(np.std(scores))
            self.anomaly_threshold = max(self.anomaly_threshold, mean_sc + 3.5 * std_sc)
            self.padim.threshold = self.anomaly_threshold
            print(f"-> Normal score: mean={mean_sc:.2f}, std={std_sc:.2f} | Thiết lập Anomaly Threshold: {self.anomaly_threshold:.2f}")

        save_path = self.cache_dir / save_name
        self.padim.save_stats(save_path)
        self.model_loaded = True
        return stats

    def load_model(self, stats_path: Optional[Path] = None):
        """Load pretrained PaDiM statistics."""
        path = stats_path or (self.cache_dir / "padim_normal_stats.pt")
        self.padim.load_stats(path)
        if hasattr(self.padim, "threshold") and self.padim.threshold:
            self.anomaly_threshold = self.padim.threshold
        self.model_loaded = True

    def setup_video_detector(
        self,
        video_path: Path,
        background_sample_count: int = 25,
        process_scale: float = 0.5,
        min_bottle_width: int = 300,
        min_bottle_height: int = 800,
    ):
        """Setup background and BottleDetector for a specific video."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Không thể mở video: {video_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        bg = build_background(video_path, sample_count=background_sample_count, scale=process_scale)
        self.detector = BottleDetector(
            w, h, bg,
            process_scale=process_scale,
            min_bottle_width=min_bottle_width,
            min_bottle_height=min_bottle_height,
        )
        self.tracker.reset()

    def process_frame(
        self,
        frame: np.ndarray,
        liquid_rel_config: Dict[str, float],
        frame_idx: int = 0,
        skip_initial: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """
        Process a single video frame:
        1. Detect bottle bbox
        2. Extract Liquid ROI
        3. Predict anomaly heatmap & score with PaDiM
        4. Localize foreign objects via morphology
        5. Filter with Temporal Tracker
        """
        debug_info: Dict[str, Any] = {
            "has_bottle": False,
            "bottle_bbox": None,
            "liquid_bbox": None,
            "anomaly_score": 0.0,
            "anomaly_map": None,
            "liquid_crop": None,
        }

        deliverable: Dict[str, Any] = {
            "is_foreign_object": False,
            "confidence": 0.0,
            "bbox": None,
        }

        if skip_initial:
            # Vẫn cho frame qua detector để duy trì frame lag
            if self.detector is not None:
                self.detector.process(frame)
            return deliverable, debug_info

        if self.detector is None:
            raise RuntimeError("Chưa setup detector cho video! Hãy gọi setup_video_detector() trước.")

        bbox, _ = self.detector.process(frame)
        if bbox is None:
            self.tracker.update([])
            return deliverable, debug_info

        bx, by, bw, bh = bbox
        debug_info["has_bottle"] = True
        debug_info["bottle_bbox"] = [bx, by, bw, bh]

        # Tính tọa độ Liquid ROI
        rx = liquid_rel_config.get("rel_x", 0.03)
        ry = liquid_rel_config.get("rel_y", 0.35)
        rw = liquid_rel_config.get("rel_w", 0.90)
        rh = liquid_rel_config.get("rel_h", 0.60)

        lx1 = int(round(bx + bw * rx))
        ly1 = int(round(by + bh * ry))
        lw = int(round(bw * rw))
        lh = int(round(bh * rh))
        lx2 = lx1 + lw
        ly2 = ly1 + lh

        h_orig, w_orig = frame.shape[:2]
        lx1 = max(0, min(lx1, w_orig - 1))
        ly1 = max(0, min(ly1, h_orig - 1))
        lx2 = max(lx1 + 1, min(lx2, w_orig))
        ly2 = max(ly1 + 1, min(ly2, h_orig))

        debug_info["liquid_bbox"] = [lx1, ly1, lx2, ly2]

        crop_liquid = frame[ly1:ly2, lx1:lx2]
        if crop_liquid.size == 0 or crop_liquid.shape[0] < 20 or crop_liquid.shape[1] < 20:
            self.tracker.update([])
            return deliverable, debug_info

        debug_info["liquid_crop"] = crop_liquid

        # 3. PaDiM Inference
        score, amap = self.padim.predict(crop_liquid, gaussian_sigma=4.0)
        debug_info["anomaly_score"] = score
        debug_info["anomaly_map"] = amap

        # 4. Localization: Phân ngưỡng & tìm Contours dị vật trên Liquid crop
        binary_mask = (amap > self.anomaly_threshold).astype(np.uint8) * 255
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel)
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self.min_defect_area:
                cx, cy, cw, ch = cv2.boundingRect(cnt)
                # Map ngược về tọa độ frame gốc
                orig_x1 = lx1 + cx
                orig_y1 = ly1 + cy
                orig_x2 = orig_x1 + cw
                orig_y2 = orig_y1 + ch
                conf = min(0.99, max(0.5, float(score / max(1.0, self.anomaly_threshold * 1.5))))
                detections.append({
                    "bbox": [orig_x1, orig_y1, orig_x2, orig_y2],
                    "confidence": conf,
                    "area": float(area),
                })

        # 5. Temporal Consistency Tracking
        is_defect, confirmed = self.tracker.update(detections)

        if is_defect and confirmed is not None and score > self.anomaly_threshold:
            deliverable["is_foreign_object"] = True
            deliverable["confidence"] = round(float(confirmed["confidence"]), 2)
            deliverable["bbox"] = confirmed["bbox"]
            deliverable["anomaly_score"] = round(score, 2)
        else:
            deliverable["is_foreign_object"] = False
            deliverable["confidence"] = 0.0
            deliverable["bbox"] = None
            deliverable["anomaly_score"] = round(score, 2)

        return deliverable, debug_info
