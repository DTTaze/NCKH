"""
Pure Computer Vision Baseline for Foreign Object Detection.
Implements Stage 2 (Difference Logic) and Stage 4 (Localization) from docs/implementation_plan.md.
"""

from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import cv2
import numpy as np

from .bottle_detector import BottleDetector, build_background
from .liquid_mask import crop_bottle_roi, TARGET_SIZE


def build_normal_template(
    normal_video_path: Path,
    sample_limit: int = 30,
    target_size: Tuple[int, int] = TARGET_SIZE,
    cache_path: Optional[Path] = None,
) -> np.ndarray:
    """
    Build a clean normal bottle template by sampling normal bottle ROIs from a normal video
    (e.g., normal/IMG_0858.mov) and computing the pixel-wise median.
    """
    if cache_path is not None and cache_path.exists():
        template = np.load(str(cache_path))
        return template

    cap = cv2.VideoCapture(str(normal_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open normal reference video: {normal_video_path}")

    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    bg = build_background(normal_video_path, sample_count=20, scale=0.5)
    detector = BottleDetector(w, h, bg)

    aligned_samples: List[np.ndarray] = []
    # Sample throughout the video to capture different frames of the normal bottle
    step = max(1, total // (sample_limit * 3))
    for frame_idx in range(0, total, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            break
        bbox, _ = detector.process(frame)
        if bbox is not None:
            aligned = crop_bottle_roi(frame, bbox, target_size)
            if aligned is not None:
                aligned_samples.append(aligned)
                if len(aligned_samples) >= sample_limit:
                    break
    cap.release()

    if not aligned_samples:
        raise RuntimeError(
            f"Could not extract any valid normal bottle ROIs from {normal_video_path}."
        )

    # Median aggregation eliminates sporadic moving bubbles or minor noise
    template = np.median(np.stack(aligned_samples), axis=0).astype(np.uint8)

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(cache_path), template)

    return template


def compute_anomaly_map(
    current_bottle: np.ndarray,
    normal_template: np.ndarray,
    liquid_mask: Optional[np.ndarray] = None,
    blur_ksize: int = 3,
) -> np.ndarray:
    """
    Compute pixel-level difference between current bottle and normal template.
    Returns grayscale anomaly map restricted to liquid mask.
    """
    diff = cv2.absdiff(current_bottle, normal_template)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    if blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        diff_gray = cv2.GaussianBlur(diff_gray, (k, k), 0)

    if liquid_mask is not None:
        diff_gray = cv2.bitwise_and(diff_gray, diff_gray, mask=liquid_mask)

    return diff_gray


def localize_foreign_objects(
    diff_map: np.ndarray,
    liquid_mask: np.ndarray,
    threshold: int = 25,
    min_area: int = 15,
    max_area: int = 15000,
    morph_open: int = 3,
    morph_close: int = 5,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Stage 4 Localization:
    1. Threshold anomaly map -> binary map.
    2. Morphological opening and closing to clean noise and connect broken parts.
    3. Connected components / contours to locate defects.
    4. Filter by area and compute confidence.

    Returns:
        detections: list of candidate dicts with 'bbox' [x1, y1, x2, y2], 'confidence', 'area'.
        binary_map: processed binary anomaly map.
    """
    _, binary = cv2.threshold(diff_map, threshold, 255, cv2.THRESH_BINARY)

    if morph_open > 1:
        k_open = morph_open if morph_open % 2 == 1 else morph_open + 1
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_OPEN, np.ones((k_open, k_open), np.uint8)
        )

    if morph_close > 1:
        k_close = morph_close if morph_close % 2 == 1 else morph_close + 1
        binary = cv2.morphologyEx(
            binary, cv2.MORPH_CLOSE, np.ones((k_close, k_close), np.uint8)
        )

    # Strictly enforce liquid mask
    binary = cv2.bitwise_and(binary, binary, mask=liquid_mask)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections: List[Dict[str, Any]] = []

    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue

        x, y, bw, bh = cv2.boundingRect(c)
        roi_diff = diff_map[y : y + bh, x : x + bw]
        mean_intensity = float(np.mean(roi_diff)) if roi_diff.size > 0 else 0.0

        # Confidence metric derived from contrast and defect size
        # Clamped between 0.50 and 0.99
        score_intensity = min(1.0, mean_intensity / 80.0)
        score_area = min(1.0, area / 200.0)
        confidence = round(float(np.clip(0.40 + 0.40 * score_intensity + 0.20 * score_area, 0.50, 0.99)), 2)

        detections.append(
            {
                "bbox": [x, y, x + bw, y + bh],
                "area": float(area),
                "confidence": confidence,
                "mean_intensity": mean_intensity,
            }
        )

    # Sort largest/most confident defect first
    detections.sort(key=lambda d: (d["confidence"], d["area"]), reverse=True)
    return detections, binary
