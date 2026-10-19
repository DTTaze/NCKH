"""
Bottle Detector module based on Motion Difference + Background Subtraction.
Inherited and modularized from kien/notebooks/motion_diff_bottle_bbox_v4.1 copy.ipynb.
"""

from collections import deque
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any
import cv2
import numpy as np


def odd(v: float) -> int:
    """Ensure kernel size is an odd positive integer."""
    v = max(1, int(v))
    return v if v % 2 else v + 1


def clamp_box(b: Optional[Tuple[float, float, float, float]], w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    """Clamp bounding box (x, y, bw, bh) inside frame boundary."""
    if b is None:
        return None
    x, y, bw, bh = [int(round(v)) for v in b]
    x = max(0, min(x, w - 1))
    y = max(0, min(y, h - 1))
    bw = max(1, min(bw, w - x))
    bh = max(1, min(bh, h - y))
    return x, y, bw, bh


def expand_box(
    b: Optional[Tuple[int, int, int, int]], w: int, h: int, mx: float, my: float
) -> Optional[Tuple[int, int, int, int]]:
    """Expand box by margin fractions mx, my."""
    if b is None:
        return None
    x, y, bw, bh = b
    dx = int(bw * mx)
    dy = int(bh * my)
    return clamp_box((x - dx, y - dy, bw + 2 * dx, bh + 2 * dy), w, h)


def union_boxes(boxes: List[Optional[Tuple[int, int, int, int]]]) -> Optional[Tuple[int, int, int, int]]:
    """Compute bounding box covering all input boxes."""
    valid = [b for b in boxes if b is not None]
    if not valid:
        return None
    x1 = min(b[0] for b in valid)
    y1 = min(b[1] for b in valid)
    x2 = max(b[0] + b[2] for b in valid)
    y2 = max(b[1] + b[3] for b in valid)
    return x1, y1, x2 - x1, y2 - y1


def scale_box(
    b: Optional[Tuple[int, int, int, int]], scale: float, w: int, h: int
) -> Optional[Tuple[int, int, int, int]]:
    """Scale box coordinates from downscaled space back to full resolution."""
    if b is None:
        return None
    x, y, bw, bh = b
    inv = 1.0 / scale
    return clamp_box((x * inv, y * inv, bw * inv, bh * inv), w, h)


def scan_bounds(height: int, top_ratio: float = 0.20, bottom_ratio: float = 0.18) -> Tuple[int, int]:
    """Calculate vertical scan limits to avoid conveyor bottom and non-bottle top."""
    y1 = int(round(height * top_ratio))
    y2 = int(round(height * (1.0 - bottom_ratio)))
    y1 = max(0, min(y1, height - 1))
    y2 = max(y1 + 1, min(y2, height))
    return y1, y2


def apply_scan_mask(
    mask: np.ndarray, top_ratio: float = 0.20, bottom_ratio: float = 0.18
) -> np.ndarray:
    """Zero out rows outside vertical scan boundaries."""
    h = mask.shape[0]
    y1, y2 = scan_bounds(h, top_ratio, bottom_ratio)
    out = np.zeros_like(mask)
    out[y1:y2, :] = mask[y1:y2, :]
    return out


def resize_scale(frame: np.ndarray, scale: float) -> np.ndarray:
    """Resize image by scaling factor."""
    if scale == 1.0:
        return frame
    h, w = frame.shape[:2]
    return cv2.resize(
        frame,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def build_background(
    video_path: Path, sample_count: int = 25, scale: float = 0.5
) -> np.ndarray:
    """Build background reference by computing median of evenly sampled frames."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    idxs = np.linspace(0, total - 1, min(sample_count, total), dtype=int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            frames.append(resize_scale(frame, scale))
    cap.release()
    if not frames:
        raise RuntimeError(f"Failed to build background reference from {video_path}")
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


class Smoother:
    """Exponential moving average smoother for bounding boxes across frames."""

    def __init__(self, alpha: float = 0.35, max_missed: int = 8):
        self.alpha = alpha
        self.max_missed = max_missed
        self.prev: Optional[np.ndarray] = None
        self.missed = 0

    def update(
        self, b: Optional[Tuple[int, int, int, int]]
    ) -> Optional[Tuple[int, int, int, int]]:
        if b is None:
            self.missed += 1
            if self.prev is not None and self.missed <= self.max_missed:
                return tuple(int(round(v)) for v in self.prev)
            self.prev = None
            return None
        arr = np.array(b, dtype=np.float32)
        self.prev = arr if self.prev is None else self.alpha * arr + (1 - self.alpha) * self.prev
        self.missed = 0
        return tuple(int(round(v)) for v in self.prev)


class BottleDetector:
    """
    Two-stage detector:
    1. Motion difference identifies moving region.
    2. Background subtraction refines full bottle boundary.
    """

    def __init__(
        self,
        w: int,
        h: int,
        bg: np.ndarray,
        process_scale: float = 0.5,
        frame_lag: int = 5,
        gaussian_blur: int = 5,
        motion_threshold: int = 18,
        min_motion_area_ratio: float = 0.00035,
        motion_open_kernel: int = 3,
        motion_close_kernel: int = 9,
        motion_dilate_kernel: int = 7,
        motion_dilate_iter: int = 2,
        motion_roi_margin_x: float = 0.40,
        motion_roi_margin_y: float = 0.20,
        scan_top_ratio: float = 0.20,
        scan_bottom_ratio: float = 0.18,
        background_threshold: int = 22,
        background_open_kernel: int = 3,
        background_close_kernel: int = 11,
        background_dilate_kernel: int = 5,
        min_foreground_area_ratio: float = 0.001,
        bbox_padding_x: float = 0.05,
        bbox_padding_y: float = 0.06,
        smooth_alpha: float = 0.35,
        max_missed_frames: int = 8,
        min_bottle_width: int = 300,
        min_bottle_height: int = 800,
    ):
        self.w = w
        self.h = h
        self.bg = bg
        self.scale = process_scale
        self.frame_lag = frame_lag
        self.gaussian_blur = gaussian_blur
        self.motion_threshold = motion_threshold
        self.min_motion_area_ratio = min_motion_area_ratio
        self.motion_open_kernel = motion_open_kernel
        self.motion_close_kernel = motion_close_kernel
        self.motion_dilate_kernel = motion_dilate_kernel
        self.motion_dilate_iter = motion_dilate_iter
        self.motion_roi_margin_x = motion_roi_margin_x
        self.motion_roi_margin_y = motion_roi_margin_y
        self.scan_top_ratio = scan_top_ratio
        self.scan_bottom_ratio = scan_bottom_ratio
        self.background_threshold = background_threshold
        self.background_open_kernel = background_open_kernel
        self.background_close_kernel = background_close_kernel
        self.background_dilate_kernel = background_dilate_kernel
        self.min_foreground_area_ratio = min_foreground_area_ratio
        self.bbox_padding_x = bbox_padding_x
        self.bbox_padding_y = bbox_padding_y
        self.min_bottle_width = min_bottle_width
        self.min_bottle_height = min_bottle_height

        self.hist: deque = deque(maxlen=self.frame_lag + 1)
        self.smooth = Smoother(smooth_alpha, max_missed_frames)

    def motion(self, small: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        k = odd(self.gaussian_blur)
        if k > 1:
            gray = cv2.GaussianBlur(gray, (k, k), 0)
        self.hist.append(gray)
        if len(self.hist) < self.frame_lag + 1:
            return None, None
        diff = cv2.absdiff(self.hist[-1], self.hist[0])
        _, mask = cv2.threshold(diff, self.motion_threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            np.ones((odd(self.motion_open_kernel), odd(self.motion_open_kernel)), np.uint8),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((odd(self.motion_close_kernel), odd(self.motion_close_kernel)), np.uint8),
        )
        mask = cv2.dilate(
            mask,
            np.ones((odd(self.motion_dilate_kernel), odd(self.motion_dilate_kernel)), np.uint8),
            iterations=self.motion_dilate_iter,
        )
        mask = apply_scan_mask(mask, self.scan_top_ratio, self.scan_bottom_ratio)
        return diff, mask

    def coarse_box(self, mask: Optional[np.ndarray]) -> Optional[Tuple[int, int, int, int]]:
        if mask is None:
            return None
        h, w = mask.shape
        min_area = h * w * self.min_motion_area_ratio
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]
        if not boxes:
            return None
        boxes = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:8]
        return union_boxes(boxes)

    def foreground(
        self, small: np.ndarray, roi: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        h, w = small.shape[:2]
        x, y, rw, rh = clamp_box(roi, w, h)
        diff = cv2.absdiff(small, self.bg)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, self.background_threshold, 255, cv2.THRESH_BINARY)
        roi_mask = np.zeros_like(mask)
        roi_mask[y : y + rh, x : x + rw] = mask[y : y + rh, x : x + rw]
        mask = roi_mask
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            np.ones((odd(self.background_open_kernel), odd(self.background_open_kernel)), np.uint8),
        )
        mask = cv2.morphologyEx(
            mask,
            cv2.MORPH_CLOSE,
            np.ones((odd(self.background_close_kernel), odd(self.background_close_kernel)), np.uint8),
            iterations=2,
        )
        mask = cv2.dilate(
            mask,
            np.ones((odd(self.background_dilate_kernel), odd(self.background_dilate_kernel)), np.uint8),
        )
        mask = apply_scan_mask(mask, self.scan_top_ratio, self.scan_bottom_ratio)
        return diff, mask

    def foreground_box(
        self, mask: Optional[np.ndarray], roi: Tuple[int, int, int, int]
    ) -> Optional[Tuple[int, int, int, int]]:
        if mask is None:
            return None
        h, w = mask.shape
        x, y, rw, rh = roi
        min_area = max(10, rw * rh * self.min_foreground_area_ratio)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = [cv2.boundingRect(c) for c in contours if cv2.contourArea(c) >= min_area]
        if not boxes:
            return None
        selected = []
        for b in boxes:
            bx, by, bw, bh = b
            if bx + bw < x or bx > x + rw or by + bh < y or by > y + rh:
                continue
            selected.append(b)
        if not selected:
            return None
        box = union_boxes(selected)
        return expand_box(box, w, h, self.bbox_padding_x, self.bbox_padding_y)

    def process(
        self, frame: np.ndarray
    ) -> Tuple[Optional[Tuple[int, int, int, int]], Dict[str, Any]]:
        """
        Process a single full-resolution frame.
        Returns:
            final_box: (x, y, bw, bh) in original frame coordinates, or None.
            debug_info: intermediate masks and coordinates for visualization.
        """
        small = resize_scale(frame, self.scale)
        diff, motion_mask = self.motion(small)
        coarse = self.coarse_box(motion_mask)
        fg_diff = fg_mask = raw = None
        roi = None
        if coarse is not None:
            sh, sw = small.shape[:2]
            roi = expand_box(
                coarse, sw, sh, self.motion_roi_margin_x, self.motion_roi_margin_y
            )
            fg_diff, fg_mask = self.foreground(small, roi)
            raw = self.foreground_box(fg_mask, roi) or coarse

        raw_orig = scale_box(raw, self.scale, self.w, self.h)
        # Loại bỏ các vùng chuyển động nhỏ (ví dụ gợn sóng mặt nước khi cả chai đứng yên)
        if raw_orig is not None:
            rx, ry, rw, rh = raw_orig
            if rw < self.min_bottle_width or rh < self.min_bottle_height:
                raw_orig = None

        final = self.smooth.update(raw_orig)
        if final is not None:
            final = clamp_box(final, self.w, self.h)
            fx, fy, fw, fh = final
            if fw < self.min_bottle_width or fh < self.min_bottle_height:
                final = None

        return final, {
            "small": small,
            "motion_diff": diff,
            "motion_mask": motion_mask,
            "motion_box": coarse,
            "roi": roi,
            "bg_diff": fg_diff,
            "fg_mask": fg_mask,
            "raw": raw,
        }
