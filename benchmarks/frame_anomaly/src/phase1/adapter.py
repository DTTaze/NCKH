"""
Phase 1 Preprocessing and Extraction Adapter.

Extracts and modularizes the Phase 1 bottle tracking, canonical alignment,
and liquid ROI masking algorithms without running the interactive notebook.
Guarantees bit-identical output given identical input frames and parameters.
"""

from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import hashlib
import json
import math
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    process_scale: float = 0.25
    segmentation_mode: str = "color_backlight"
    color_min_saturation: int = 60
    color_min_value: int = 25
    color_vertical_open_ratio: float = 0.06
    background_samples: int = 25
    background_threshold: int = 22
    blur_kernel: int = 5
    morph_open: int = 3
    morph_close: int = 5
    min_component_area_ratio: float = 0.002
    min_aspect_ratio: float = 1.60
    max_aspect_ratio: float = 7.00
    segmentation_top_ratio: float = 0.01
    segmentation_bottom_exclusion_ratio: float = 0.04

    pose_method: str = "pca"
    smooth_alpha: float = 0.30
    smooth_center_alpha: float = 0.70
    max_missed_frames: int = 3
    min_tracking_confidence: float = 0.35
    max_abs_angle_deg: float = 30.0
    max_center_jump_ratio: float = 0.12
    max_angle_jump_deg: float = 12.0

    inspection_zone: Tuple[float, float, float, float] = (0.12, 0.08, 0.88, 0.92)
    min_visible_ratio: float = 0.95
    border_margin_ratio: float = 0.008
    max_padding_ratio: float = 0.08

    canonical_bottle_width: int = 256
    canonical_bottle_height: int = 512
    align_width_margin: float = 0.10
    align_height_margin: float = 0.04

    liquid_search_top_ratio: float = 0.12
    liquid_search_bottom_ratio: float = 0.40
    liquid_level_alpha: float = 0.30
    liquid_level_max_missed: int = 3
    min_liquid_level_confidence: float = 0.12
    surface_exclusion_ratio: float = 0.04
    bottom_exclusion_ratio: float = 0.12
    hard_border_exclusion_ratio: float = 0.08
    soft_border_full_weight_ratio: float = 0.12

    debug_panel_width: int = 480
    debug_panel_height: int = 360

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PreprocessConfig:
        fields_set = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in fields_set}
        if "inspection_zone" in filtered and isinstance(filtered["inspection_zone"], list):
            filtered["inspection_zone"] = tuple(filtered["inspection_zone"])
        return cls(**filtered)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["inspection_zone"] = list(self.inspection_zone)
        return d

    def config_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalized_name(name: str) -> str:
    """NFC normalize and lowercase string for robust Unicode comparison."""
    return unicodedata.normalize("NFC", name).casefold()


def read_image(path: Path) -> np.ndarray:
    """Windows Unicode-safe image loader."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode image: {path}")
    return image


def read_mask(path: Path) -> np.ndarray:
    """Windows Unicode-safe grayscale/mask loader."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Mask not found: {path}")
    raw = np.fromfile(str(path), dtype=np.uint8)
    mask = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to decode mask: {path}")
    return mask


def write_image(path: Path, image: np.ndarray) -> None:
    """Windows Unicode-safe image writer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise RuntimeError(f"Failed to encode image for: {path}")
    path.write_bytes(encoded.tobytes())


def odd(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 else value + 1


def resize_by_scale(image: np.ndarray, scale: float, interpolation=cv2.INTER_AREA) -> np.ndarray:
    if scale == 1.0:
        return image.copy()
    h, w = image.shape[:2]
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interpolation)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    flood = mask.copy()
    padded = cv2.copyMakeBorder(flood, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(padded, None, (0, 0), 255)
    background = padded[1:-1, 1:-1]
    return cv2.bitwise_or(mask, cv2.bitwise_not(background))


def build_temporal_median_background(video_path: Path, cfg: PreprocessConfig) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    indices = np.linspace(0, total - 1, min(total, cfg.background_samples), dtype=int)
    samples = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok:
            samples.append(resize_by_scale(frame, cfg.process_scale))
    cap.release()
    if not samples:
        raise RuntimeError(f"Failed to extract background frames from {video_path}")
    return np.median(np.stack(samples), axis=0).astype(np.uint8)


class BottleSegmenter:
    def __init__(self, background: Optional[np.ndarray], cfg: PreprocessConfig):
        self.background = background
        self.cfg = cfg

    def segment_temporal(self, frame: np.ndarray) -> Dict[str, Any]:
        small = resize_by_scale(frame, self.cfg.process_scale)
        diff = cv2.absdiff(small, self.background)
        diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(diff_gray, (odd(self.cfg.blur_kernel), odd(self.cfg.blur_kernel)), 0)
        _, raw_mask = cv2.threshold(blurred, self.cfg.background_threshold, 255, cv2.THRESH_BINARY)
        clean = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, np.ones((odd(self.cfg.morph_open),) * 2, np.uint8))
        clean = cv2.morphologyEx(
            clean,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (odd(self.cfg.morph_close), odd(self.cfg.morph_close * 2))),
            iterations=2,
        )
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = clean.shape
        min_area = h * w * self.cfg.min_component_area_ratio
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, bw, bh = cv2.boundingRect(contour)
            aspect = max(bh, bw) / max(1, min(bh, bw))
            if area < min_area or not (self.cfg.min_aspect_ratio <= aspect <= self.cfg.max_aspect_ratio):
                continue
            center_bias = 1.0 - abs((x + bw / 2) / w - 0.5)
            candidates.append((area * max(0.2, center_bias), contour))

        selected_small = np.zeros_like(clean)
        contour_small = None
        if candidates:
            contour_small = max(candidates, key=lambda item: item[0])[1]
            cv2.drawContours(selected_small, [contour_small], -1, 255, thickness=cv2.FILLED)
            selected_small = fill_holes(selected_small)

        full_h, full_w = frame.shape[:2]
        selected = cv2.resize(selected_small, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
        raw_full = cv2.resize(raw_mask, (full_w, full_h), interpolation=cv2.INTER_NEAREST)
        contours_full, _ = cv2.findContours(selected, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours_full, key=cv2.contourArea) if contours_full else None
        return {
            "mask": selected,
            "raw_mask": raw_full,
            "contour": contour,
            "diff": cv2.resize(diff_gray, (full_w, full_h), interpolation=cv2.INTER_LINEAR),
        }

    def segment(self, frame: np.ndarray) -> Dict[str, Any]:
        if self.cfg.segmentation_mode == "temporal_median":
            return self.segment_temporal(frame)
        if self.cfg.segmentation_mode != "color_backlight":
            raise ValueError(f"Invalid segmentation_mode: {self.cfg.segmentation_mode}")
        small = resize_by_scale(frame, self.cfg.process_scale)
        hue, saturation, value = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
        raw = np.uint8(((hue <= 25) | (hue >= 170)) &
                       (saturation >= self.cfg.color_min_saturation) &
                       (value >= self.cfg.color_min_value)) * 255
        h, w = raw.shape
        raw[:round(h * self.cfg.segmentation_top_ratio)] = 0
        raw[round(h * (1 - self.cfg.segmentation_bottom_exclusion_ratio)):] = 0
        vertical_kernel = np.ones((odd(h * self.cfg.color_vertical_open_ratio), odd(self.cfg.morph_open)), np.uint8)
        opened = cv2.morphologyEx(raw, cv2.MORPH_OPEN, vertical_kernel)
        clean = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, np.ones((odd(self.cfg.morph_close),) * 2, np.uint8))
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            if area >= h * w * self.cfg.min_component_area_ratio and self.cfg.min_aspect_ratio <= bh / max(1, bw) <= self.cfg.max_aspect_ratio:
                candidates.append((area, contour))
        cap_mask = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((odd(self.cfg.morph_open),) * 2, np.uint8))
        cap_contours, _ = cv2.findContours(cap_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        selected = np.zeros_like(raw)
        if candidates:
            body = max(candidates, key=lambda item: item[0])[1]
            bx, by, bw, bh = cv2.boundingRect(body)
            parts = [body]
            for contour in cap_contours:
                x, y, cw, ch = cv2.boundingRect(contour)
                if (cv2.contourArea(contour) >= max(12, bw * bh * 0.002)
                        and by - 0.35 * bh <= y < by
                        and bx <= x + cw / 2 <= bx + bw and cw <= 1.25 * bw):
                    parts.append(contour)
            cv2.drawContours(selected, [cv2.convexHull(np.concatenate(parts))], -1, 255, cv2.FILLED)
        fh, fw = frame.shape[:2]
        mask = cv2.resize(selected, (fw, fh), interpolation=cv2.INTER_NEAREST)
        full_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return {
            "mask": mask,
            "raw_mask": cv2.resize(raw, (fw, fh), interpolation=cv2.INTER_NEAREST),
            "contour": max(full_contours, key=cv2.contourArea) if full_contours else None,
            "diff": None,
        }


def wrap_angle_90(angle_deg: float) -> float:
    return float((angle_deg + 90.0) % 180.0 - 90.0)


def long_axis_angle_from_vector(vector_xy: np.ndarray) -> float:
    vx, vy = float(vector_xy[0]), float(vector_xy[1])
    if vy > 0:
        vx, vy = -vx, -vy
    return wrap_angle_90(math.degrees(math.atan2(vx, -vy)))


def contour_pose(contour: Optional[np.ndarray], frame_shape: Tuple[int, ...]) -> Optional[Dict[str, Any]]:
    if contour is None or len(contour) < 5:
        return None
    h, w = frame_shape[:2]
    x, y, bw, bh = cv2.boundingRect(contour)
    rect = cv2.minAreaRect(contour)
    box = cv2.boxPoints(rect).astype(np.float32)
    edges = np.roll(box, -1, axis=0) - box
    lengths = np.linalg.norm(edges, axis=1)
    long_edge = edges[int(np.argmax(lengths))]
    mar_angle = long_axis_angle_from_vector(long_edge)
    long_size, short_size = float(np.max(lengths)), float(np.min(lengths))

    points = contour.reshape(-1, 2).astype(np.float32)
    mean, eigenvectors, eigenvalues = cv2.PCACompute2(points, mean=None)
    pca_vector = eigenvectors[0]
    pca_angle = long_axis_angle_from_vector(pca_vector)

    frame_polygon = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    intersection_area, _ = cv2.intersectConvexConvex(box, frame_polygon)
    rect_area = max(1.0, float(cv2.contourArea(box)))
    visible_ratio = float(np.clip(intersection_area / rect_area, 0.0, 1.0))
    touches_border = bool(x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1)
    if touches_border:
        visible_ratio = min(visible_ratio, 0.94)

    return {
        "bbox": (int(x), int(y), int(bw), int(bh)),
        "center": (float(rect[0][0]), float(rect[0][1])),
        "width": short_size,
        "height": long_size,
        "angle_min_area_rect": mar_angle,
        "angle_pca": pca_angle,
        "visible_ratio": visible_ratio,
        "touches_border": touches_border,
        "box_points": box,
        "area": float(cv2.contourArea(contour)),
    }


def select_pose_angle(pose: Dict[str, Any], method: str) -> float:
    if method == "pca":
        return float(pose["angle_pca"])
    if method == "min_area_rect":
        return float(pose["angle_min_area_rect"])
    raise ValueError(f"Invalid pose_method: {method}")


def shortest_angle_delta(new_angle: float, old_angle: float) -> float:
    return wrap_angle_90(new_angle - old_angle)


class PoseTracker:
    def __init__(self, cfg: PreprocessConfig):
        self.cfg = cfg
        self.state: Optional[np.ndarray] = None
        self.missed = 0
        self.confidence = 0.0
        self.active_track_id: Optional[int] = None
        self.next_track_id = 1

    def reset(self) -> None:
        self.state = None
        self.missed = 0
        self.confidence = 0.0
        self.active_track_id = None

    def update(self, measurement: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if measurement is None:
            self.missed += 1
            self.confidence *= 0.80
            if self.state is None or self.missed > self.cfg.max_missed_frames or self.confidence < self.cfg.min_tracking_confidence:
                self.reset()
                return None
        else:
            measured = np.array([
                measurement["center"][0], measurement["center"][1],
                measurement["width"], measurement["height"], measurement["angle"],
            ], dtype=np.float32)
            if self.state is None:
                self.state = measured
                self.active_track_id = self.next_track_id
                self.next_track_id += 1
            else:
                alpha = self.cfg.smooth_alpha
                center_alpha = self.cfg.smooth_center_alpha
                self.state[:2] = center_alpha * measured[:2] + (1 - center_alpha) * self.state[:2]
                self.state[2:4] = alpha * measured[2:4] + (1 - alpha) * self.state[2:4]
                self.state[4] = wrap_angle_90(self.state[4] + alpha * shortest_angle_delta(measured[4], self.state[4]))
            self.missed = 0
            self.confidence = min(1.0, max(0.7, self.confidence + 0.20))

        cx, cy, width, height, angle = self.state.tolist()
        return {
            "center": (cx, cy),
            "width": width,
            "height": height,
            "angle": angle,
            "confidence": self.confidence,
            "missed": self.missed,
            "predicted": measurement is None,
            "bottle_id": self.active_track_id,
        }


class ScalarTracker:
    def __init__(self, alpha: float, max_missed: int):
        self.alpha = alpha
        self.max_missed = max_missed
        self.value: Optional[float] = None
        self.missed = 0

    def reset(self) -> None:
        self.value = None
        self.missed = 0

    def update(self, measurement: Optional[float]) -> Optional[int]:
        if measurement is None:
            self.missed += 1
            if self.value is None or self.missed > self.max_missed:
                self.reset()
                return None
        else:
            self.value = float(measurement) if self.value is None else self.alpha * float(measurement) + (1 - self.alpha) * self.value
            self.missed = 0
        return int(round(self.value))


def align_canonical(frame: np.ndarray, mask: np.ndarray, tracked_pose: Dict[str, Any], cfg: PreprocessConfig) -> Dict[str, Any]:
    h, w = frame.shape[:2]
    center = tuple(map(float, tracked_pose["center"]))
    transform = cv2.getRotationMatrix2D(center, float(tracked_pose["angle"]), 1.0)
    crop_w = max(8.0, tracked_pose["width"] * (1 + 2 * cfg.align_width_margin))
    crop_h = max(8.0, tracked_pose["height"] * (1 + 2 * cfg.align_height_margin))
    tw, th = cfg.canonical_bottle_width, cfg.canonical_bottle_height
    transform[0, 2] -= center[0] - crop_w / 2
    transform[1, 2] -= center[1] - crop_h / 2
    transform[0] *= tw / crop_w
    transform[1] *= th / crop_h
    canonical = cv2.warpAffine(frame, transform, (tw, th), flags=cv2.INTER_LINEAR)
    canonical_mask = cv2.warpAffine(mask, transform, (tw, th), flags=cv2.INTER_NEAREST)
    validity = cv2.warpAffine(np.full((h, w), 255, np.uint8), transform, (tw, th), flags=cv2.INTER_NEAREST)
    canonical = cv2.bitwise_and(canonical, canonical, mask=canonical_mask)
    return {
        "canonical_bottle": canonical,
        "canonical_bottle_mask": canonical_mask,
        "padding_ratio": 1.0 - np.count_nonzero(validity) / validity.size,
        "rotation_matrix": transform,
    }


def detect_liquid_level(
    canonical: np.ndarray,
    bottle_mask: np.ndarray,
    previous_y: Optional[int],
    cfg: PreprocessConfig,
) -> Tuple[Optional[int], float, np.ndarray]:
    gray = cv2.cvtColor(canonical, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    y1 = int(round(h * cfg.liquid_search_top_ratio))
    y2 = int(round(h * cfg.liquid_search_bottom_ratio))
    inner = cv2.erode(bottle_mask, np.ones((5, 5), np.uint8), iterations=1) > 0
    if cfg.segmentation_mode == "color_backlight":
        hue, saturation, value = cv2.split(cv2.cvtColor(canonical, cv2.COLOR_BGR2HSV))
        colored = ((hue <= 25) | (hue >= 170)) & (saturation >= cfg.color_min_saturation) & (value >= cfg.color_min_value) & (bottle_mask > 0)
        fractions = np.sum(colored, axis=1) / np.maximum(1, np.sum(bottle_mask > 0, axis=1))
        candidates = [y for y in range(y1, min(y2, h - 6))
                      if fractions[y] >= 0.65 and np.mean(fractions[y:y + 6]) >= 0.70]
        if not candidates:
            return None, 0.0, fractions.astype(np.float32)
        candidate = candidates[0]
        upper = float(np.mean(fractions[max(y1, candidate - 6):candidate])) if candidate > y1 else 1.0
        confidence = float(np.clip(np.mean(fractions[candidate:candidate + 6]) - upper, 0, 1))
        return (candidate if confidence >= cfg.min_liquid_level_confidence else None), confidence, fractions.astype(np.float32)
    grad = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    scores = np.zeros(h, dtype=np.float32)
    for y in range(max(1, y1), min(h - 1, y2)):
        row = grad[max(0, y - 1): min(h, y + 2)]
        valid = inner[max(0, y - 1): min(h, y + 2)]
        if np.count_nonzero(valid) >= 0.15 * w:
            scores[y] = float(np.mean(row[valid]))
    if previous_y is not None:
        sigma = max(8.0, 0.10 * h)
        prior = np.exp(-0.5 * ((np.arange(h) - previous_y) / sigma) ** 2)
        scores *= (0.75 + 0.25 * prior).astype(np.float32)
    candidate = int(np.argmax(scores[y1:y2]) + y1)
    positive = scores[y1:y2][scores[y1:y2] > 0]
    baseline = float(np.median(positive)) if positive.size else 0.0
    peak = float(scores[candidate])
    confidence = 0.0 if peak <= 0 else float(np.clip((peak - baseline) / (peak + 1e-6), 0, 1))
    return (candidate if confidence >= cfg.min_liquid_level_confidence else None), confidence, scores


def create_liquid_masks(
    bottle_mask: np.ndarray,
    liquid_level_y: int,
    cfg: PreprocessConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    h, w = bottle_mask.shape
    top = min(h, max(0, liquid_level_y + round(cfg.surface_exclusion_ratio * h)))
    bottom = min(h, max(top + 1, round(h * (1.0 - cfg.bottom_exclusion_ratio))))
    body_band = np.zeros_like(bottle_mask)
    body_band[top:bottom] = 255
    body_mask = cv2.bitwise_and(bottle_mask, body_band)

    distance = cv2.distanceTransform((bottle_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)
    hard_distance = cfg.hard_border_exclusion_ratio * w
    full_weight_distance = max(hard_distance + 1.0, cfg.soft_border_full_weight_ratio * w)
    valid_mask = np.where((body_mask > 0) & (distance >= hard_distance), 255, 0).astype(np.uint8)
    weight_mask = np.clip(distance / full_weight_distance, 0.0, 1.0).astype(np.float32)
    weight_mask *= (valid_mask > 0).astype(np.float32)
    bottle_body_area = max(1, np.count_nonzero(body_mask))
    valid_area_ratio = float(np.count_nonzero(valid_mask) / bottle_body_area)
    return valid_mask, weight_mask, body_mask, valid_area_ratio


def center_inside_zone(center: Tuple[float, float], shape: Tuple[int, ...], zone: Tuple[float, float, float, float]) -> bool:
    h, w = shape[:2]
    x1, y1, x2, y2 = zone
    return x1 * w <= center[0] <= x2 * w and y1 * h <= center[1] <= y2 * h


class PreprocessingPipeline:
    def __init__(self, video_path: Optional[Path] = None, cfg: PreprocessConfig = PreprocessConfig()):
        self.video_path = Path(video_path) if video_path else None
        self.cfg = cfg
        self.background = build_temporal_median_background(self.video_path, cfg) if (self.video_path and cfg.segmentation_mode == "temporal_median") else None
        self.segmenter = BottleSegmenter(self.background, cfg)
        self.pose_tracker = PoseTracker(cfg)
        self.level_tracker = ScalarTracker(cfg.liquid_level_alpha, cfg.liquid_level_max_missed)
        self.previous_measurement: Optional[Dict[str, Any]] = None

    def reset(self) -> None:
        self.pose_tracker.reset()
        self.level_tracker.reset()
        self.previous_measurement = None

    def process(self, frame: np.ndarray, frame_idx: int, fps: float) -> Dict[str, Any]:
        seg = self.segmenter.segment(frame)
        raw_pose = contour_pose(seg["contour"], frame.shape)
        reasons: List[str] = []
        measurement = None
        measured_angle = None

        if raw_pose is None:
            reasons.append("segmentation_failed")
        else:
            measured_angle = select_pose_angle(raw_pose, self.cfg.pose_method)
            raw_pose["angle"] = measured_angle
            measurement = raw_pose
            if abs(measured_angle) > self.cfg.max_abs_angle_deg:
                reasons.append("angle_out_of_range")
            if raw_pose["visible_ratio"] < self.cfg.min_visible_ratio or raw_pose["touches_border"]:
                reasons.append("bottle_clipped")
            if not center_inside_zone(raw_pose["center"], frame.shape, self.cfg.inspection_zone):
                reasons.append("outside_inspection_zone")
            if self.previous_measurement is not None:
                prev_center = self.previous_measurement["center"]
                cx, cy = raw_pose["center"]
                diag = math.hypot(frame.shape[1], frame.shape[0])
                if math.hypot(cx - prev_center[0], cy - prev_center[1]) > self.cfg.max_center_jump_ratio * diag:
                    reasons.append("pose_center_jump")
                delta_angle = abs(shortest_angle_delta(measured_angle, self.previous_measurement["angle"]))
                if delta_angle > self.cfg.max_angle_jump_deg:
                    reasons.append("pose_angle_jump")
            self.previous_measurement = raw_pose

        tracked = self.pose_tracker.update(measurement)
        if tracked is None:
            self.level_tracker.reset()
            self.previous_measurement = None

        result: Dict[str, Any] = {
            "frame_idx": int(frame_idx),
            "timestamp_ms": float(1000.0 * frame_idx / max(fps, 1e-6)),
            "bottle_detected": raw_pose is not None,
            "bottle_id": int(tracked["bottle_id"]) if tracked and tracked["bottle_id"] is not None else None,
            "bottle_bbox": list(raw_pose["bbox"]) if raw_pose else None,
            "bottle_center": list(raw_pose["center"]) if raw_pose else None,
            "bottle_angle_deg": float(measured_angle) if measured_angle is not None else None,
            "bottle_angle_min_area_rect_deg": float(raw_pose["angle_min_area_rect"]) if raw_pose else None,
            "bottle_angle_pca_deg": float(raw_pose["angle_pca"]) if raw_pose else None,
            "measured_width": float(raw_pose["width"]) if raw_pose else None,
            "measured_height": float(raw_pose["height"]) if raw_pose else None,
            "smoothed_center": list(tracked["center"]) if tracked else None,
            "smoothed_angle_deg": float(tracked["angle"]) if tracked else None,
            "smoothed_width": float(tracked["width"]) if tracked else None,
            "smoothed_height": float(tracked["height"]) if tracked else None,
            "tracking_confidence": float(tracked["confidence"]) if tracked else 0.0,
            "bottle_visible_ratio": float(raw_pose["visible_ratio"]) if raw_pose else 0.0,
            "liquid_level_y": None,
            "liquid_level_confidence": 0.0,
            "inside_inspection_zone": bool(raw_pose and "outside_inspection_zone" not in reasons),
            "quality_ok": False,
            "quality_reasons": reasons,
            "valid_area_ratio": 0.0,
            "canonical_bottle": None,
            "canonical_bottle_mask": None,
            "liquid_roi": None,
            "liquid_valid_mask": None,
            "liquid_weight_mask": None,
            "raw_mask": seg["raw_mask"],
            "bottle_mask": seg["mask"],
            "raw_pose": raw_pose,
            "tracked_pose": tracked,
        }
        if tracked is None:
            if "tracking_unavailable" not in reasons:
                reasons.append("tracking_unavailable")
            return result

        aligned = align_canonical(frame, seg["mask"], tracked, self.cfg)
        result.update(aligned)
        if aligned["padding_ratio"] > self.cfg.max_padding_ratio:
            reasons.append("excessive_padding")

        previous_level = self.level_tracker.value
        candidate_y, level_conf, _ = detect_liquid_level(
            aligned["canonical_bottle"], aligned["canonical_bottle_mask"],
            None if previous_level is None else int(round(previous_level)), self.cfg,
        )
        liquid_level_y = self.level_tracker.update(candidate_y)
        result["liquid_level_y"] = liquid_level_y
        result["liquid_level_confidence"] = level_conf
        if liquid_level_y is None:
            reasons.append("liquid_level_unavailable")
            return result

        valid, weights, _, ratio = create_liquid_masks(
            aligned["canonical_bottle_mask"], liquid_level_y, self.cfg,
        )
        liquid_roi = cv2.bitwise_and(aligned["canonical_bottle"], aligned["canonical_bottle"], mask=valid)
        result.update({
            "liquid_roi": liquid_roi,
            "liquid_valid_mask": valid,
            "liquid_weight_mask": weights,
            "valid_area_ratio": ratio,
        })
        if np.count_nonzero(valid) < 100:
            reasons.append("empty_liquid_roi")
        fatal = {
            "empty_liquid_roi",
            "segmentation_failed", "angle_out_of_range", "bottle_clipped",
            "outside_inspection_zone", "pose_center_jump", "pose_angle_jump",
            "tracking_unavailable", "excessive_padding", "liquid_level_unavailable",
        }
        result["quality_ok"] = not any(reason in fatal for reason in reasons)
        return result


def discover_videos(
    dataset_dir: Path,
    excluded_dirs: Optional[Set[str]] = None,
    video_exts: Optional[Set[str]] = None,
) -> List[Path]:
    """
    Recursively discover all video files under dataset_dir, pruning excluded directories
    immediately so their contents are never inspected.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    if excluded_dirs is None:
        excluded_dirs = {normalized_name("Trên xuống")}
    else:
        excluded_dirs = {normalized_name(d) for d in excluded_dirs}
    if video_exts is None:
        video_exts = {".mov", ".mp4", ".avi", ".mkv"}

    paths: List[Path] = []
    for directory, subdirs, filenames in os.walk(dataset_dir):
        # In-place directory prune before walk explores them
        subdirs[:] = [d for d in subdirs if normalized_name(d) not in excluded_dirs]
        for f in filenames:
            path = Path(directory) / f
            if path.suffix.lower() in video_exts:
                paths.append(path)
    return sorted(paths)


def video_category(video_path: Path, dataset_dir: Path) -> str:
    """Return top-level category folder relative to dataset root."""
    rel = Path(video_path).resolve().relative_to(Path(dataset_dir).resolve())
    return rel.parts[0]


def is_normal_video(video_path: Path, dataset_dir: Path) -> bool:
    return normalized_name(video_category(video_path, dataset_dir)) == normalized_name("bình thường")


def safe_video_stem(video_path: Path, dataset_dir: Path) -> str:
    rel = Path(video_path).resolve().relative_to(Path(dataset_dir).resolve()).as_posix()
    video_hash = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:8]
    return f"{Path(video_path).stem}_{video_hash}"


def compute_video_id(video_path: Path, dataset_dir: Path) -> str:
    rel = Path(video_path).resolve().relative_to(Path(dataset_dir).resolve()).as_posix()
    return hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12]
