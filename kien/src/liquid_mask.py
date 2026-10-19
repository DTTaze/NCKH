"""
Liquid Mask & Bottle Alignment Module.
Handles cropping, normalizing bottle ROIs, and generating liquid masks
to eliminate bottle cap, base, and side-wall defects.
"""

from typing import Tuple, List, Optional
import cv2
import numpy as np


TARGET_SIZE = (256, 256)  # (width, height)


def crop_bottle_roi(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> Optional[np.ndarray]:
    """
    Crop bottle from frame using bbox (x, y, w, h) and resize to standardized target_size.
    """
    if bbox is None:
        return None
    x, y, w, h = bbox
    fh, fw = frame.shape[:2]
    x1 = max(0, min(x, fw - 1))
    y1 = max(0, min(y, fh - 1))
    x2 = max(x1 + 1, min(x + w, fw))
    y2 = max(y1 + 1, min(y + h, fh))

    roi = frame[y1:y2, x1:x2]
    if roi.size == 0 or roi.shape[0] < 5 or roi.shape[1] < 5:
        return None

    aligned = cv2.resize(roi, target_size, interpolation=cv2.INTER_AREA)
    return aligned


def create_liquid_mask(
    target_size: Tuple[int, int] = TARGET_SIZE,
    top_ratio: float = 0.28,
    bottom_ratio: float = 0.18,
    left_ratio: float = 0.26,
    right_ratio: float = 0.28,
) -> np.ndarray:
    """
    Generate binary liquid mask (255 for liquid, 0 outside) to filter out:
    - Bottle cap and neck (top_ratio)
    - Bottle base and conveyor reflections (bottom_ratio)
    - Side bottle walls, scratches, and lateral reflections (left_ratio, right_ratio)
    """
    w, h = target_size
    mask = np.zeros((h, w), dtype=np.uint8)

    y1 = int(round(h * top_ratio))
    y2 = int(round(h * (1.0 - bottom_ratio)))
    x1 = int(round(w * left_ratio))
    x2 = int(round(w * (1.0 - right_ratio)))

    y1 = max(0, min(y1, h - 1))
    y2 = max(y1 + 1, min(y2, h))
    x1 = max(0, min(x1, w - 1))
    x2 = max(x1 + 1, min(x2, w))

    mask[y1:y2, x1:x2] = 255
    return mask


def map_defect_box_to_frame(
    defect_box: Tuple[int, int, int, int],
    bottle_box: Tuple[int, int, int, int],
    target_size: Tuple[int, int] = TARGET_SIZE,
) -> List[int]:
    """
    Map defect bounding box [fx1, fy1, fx2, fy2] from aligned target_size (e.g. 256x256)
    back to original video frame coordinates [x1, y1, x2, y2].
    """
    fx1, fy1, fx2, fy2 = defect_box
    bx, by, bw, bh = bottle_box
    tw, th = target_size

    scale_x = bw / float(tw)
    scale_y = bh / float(th)

    orig_x1 = int(round(bx + fx1 * scale_x))
    orig_y1 = int(round(by + fy1 * scale_y))
    orig_x2 = int(round(bx + fx2 * scale_x))
    orig_y2 = int(round(by + fy2 * scale_y))

    return [orig_x1, orig_y1, orig_x2, orig_y2]
