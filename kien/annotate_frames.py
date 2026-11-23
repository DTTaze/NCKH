#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NCKH Frame Annotation Viewer — single-file edition.

Nguồn preprocessing: 01_dynamic_liquid_roi_phase1(3).ipynb (user upload).
Các class/function ở PHASE1_CORE được trích trực tiếp từ notebook, không thay đổi thuật toán.

Cài đặt: pip install numpy opencv-python pillow
Chạy: python annotate_frames.py
Hoặc: python annotate_frames.py --dataset /path/to/detect/dataset --stride 10
Đọc metadata liên tục mỗi frame (đảm bảo tracker), sau đó hiển thị frame cách nhau N frame.
Lưu: annotations/<category>/<video_stem>_<hash>.json và annotations/_cache/*.jsonl
"""
from __future__ import annotations
import argparse
from collections import deque
from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
import hashlib
import json
import math
import os
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

# Annotation JSON stores labels and selection. Its cached geometry is legacy preview
# data, not the source-roi-v1 contract. Metadata benchmarks load Phase 1 JSONL
# independently through src.phase1.roi and never use annotation geometry.
PIPELINE_SOURCE_HASH = "296c04754348718e"
PIPELINE_CACHE_VERSION = 2
SUPPORTED_VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv"}

# ========== PHASE1_CORE: copy of classes and functions in user notebook ==========
@dataclass
class PreprocessConfig:
    process_scale: float = 0.25
    segmentation_mode: str = "color_backlight"  # hoặc "temporal_median" để so baseline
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

    pose_method: str = "pca"  # "pca" hoặc "min_area_rect"
    smooth_alpha: float = 0.30
    smooth_center_alpha: float = 0.70
    max_missed_frames: int = 3
    min_tracking_confidence: float = 0.35
    max_abs_angle_deg: float = 30.0
    max_center_jump_ratio: float = 0.12
    max_angle_jump_deg: float = 12.0

    inspection_zone: tuple[float, float, float, float] = (0.12, 0.08, 0.88, 0.92)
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


CFG = PreprocessConfig()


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
        raise RuntimeError(f"Không mở được video: {video_path}")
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
        raise RuntimeError(f"Không lấy được frame background từ {video_path}")
    return np.median(np.stack(samples), axis=0).astype(np.uint8)


class BottleSegmenter:
    def __init__(self, background: np.ndarray, cfg: PreprocessConfig):
        self.background = background
        self.cfg = cfg

    def segment_temporal(self, frame: np.ndarray) -> dict[str, Any]:
        small = resize_by_scale(frame, self.cfg.process_scale)
        diff_bgr = cv2.absdiff(small, self.background)
        diff_gray = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2GRAY)
        k = odd(self.cfg.blur_kernel)
        diff_gray = cv2.GaussianBlur(diff_gray, (k, k), 0)
        _, raw_mask = cv2.threshold(diff_gray, self.cfg.background_threshold, 255, cv2.THRESH_BINARY)
        # Loại vùng tối trên cùng và băng chuyền/giá đỡ phía dưới. Ở bộ dữ liệu này
        # đáy chai chạm giá đỡ nên nếu không gate, hai vùng sẽ dính thành một component.
        scan_top = int(round(raw_mask.shape[0] * self.cfg.segmentation_top_ratio))
        scan_bottom = int(round(raw_mask.shape[0] * (1.0 - self.cfg.segmentation_bottom_exclusion_ratio)))
        raw_mask[:scan_top] = 0
        raw_mask[scan_bottom:] = 0

        clean = cv2.morphologyEx(
            raw_mask, cv2.MORPH_OPEN,
            np.ones((odd(self.cfg.morph_open), odd(self.cfg.morph_open)), np.uint8),
        )
        clean = cv2.morphologyEx(
            clean, cv2.MORPH_CLOSE,
            np.ones((odd(self.cfg.morph_close), odd(self.cfg.morph_close)), np.uint8),
            iterations=2,
        )
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = clean.shape
        min_area = h * w * self.cfg.min_component_area_ratio
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, bw, bh = cv2.boundingRect(contour)
            aspect = bh / max(1, bw)

            if area < min_area:
                continue

            if not (self.cfg.min_aspect_ratio <= aspect <= self.cfg.max_aspect_ratio):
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


    def segment(self, frame: np.ndarray) -> dict[str, Any]:
        if self.cfg.segmentation_mode == "temporal_median":
            return self.segment_temporal(frame)
        if self.cfg.segmentation_mode != "color_backlight":
            raise ValueError(f"segmentation_mode không hợp lệ: {self.cfg.segmentation_mode}")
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
        return {"mask": mask, "raw_mask": cv2.resize(raw, (fw, fh), interpolation=cv2.INTER_NEAREST),
                "contour": max(full_contours, key=cv2.contourArea) if full_contours else None,
                "diff": None}


def wrap_angle_90(angle_deg: float) -> float:
    return float((angle_deg + 90.0) % 180.0 - 90.0)


def long_axis_angle_from_vector(vector_xy: np.ndarray) -> float:
    vx, vy = float(vector_xy[0]), float(vector_xy[1])
    if vy > 0:  # luôn hướng vector về phía đầu chai (lên trên ảnh)
        vx, vy = -vx, -vy
    return wrap_angle_90(math.degrees(math.atan2(vx, -vy)))


def contour_pose(contour: Optional[np.ndarray], frame_shape: tuple[int, ...]) -> Optional[dict[str, Any]]:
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


def select_pose_angle(pose: dict[str, Any], method: str) -> float:
    if method == "pca":
        return float(pose["angle_pca"])
    if method == "min_area_rect":
        return float(pose["angle_min_area_rect"])
    raise ValueError(f"pose_method không hợp lệ: {method}")


def shortest_angle_delta(new_angle: float, old_angle: float) -> float:
    return wrap_angle_90(new_angle - old_angle)


class PoseTracker:
    def __init__(self, cfg: PreprocessConfig):
        self.cfg = cfg
        self.state: Optional[np.ndarray] = None  # cx, cy, width, height, angle
        self.missed = 0
        self.confidence = 0.0
        self.active_track_id: Optional[int] = None
        self.next_track_id = 1

    def reset(self) -> None:
        self.state = None
        self.missed = 0
        self.confidence = 0.0
        self.active_track_id = None

    def update(self, measurement: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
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
            "center": (cx, cy), "width": width, "height": height, "angle": angle,
            "confidence": self.confidence, "missed": self.missed,
            "predicted": measurement is None,
            "bottle_id": self.active_track_id,
        }


class ScalarTracker:
    def __init__(self, alpha: float, max_missed: int):
        self.alpha, self.max_missed = alpha, max_missed
        self.value: Optional[float] = None
        self.missed = 0

    def reset(self) -> None:
        self.value, self.missed = None, 0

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


def align_canonical(frame: np.ndarray, mask: np.ndarray, tracked_pose: dict[str, Any], cfg: PreprocessConfig) -> dict[str, Any]:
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
    return {"canonical_bottle": canonical, "canonical_bottle_mask": canonical_mask,
            "padding_ratio": 1.0 - np.count_nonzero(validity) / validity.size,
            "rotation_matrix": transform}


def detect_liquid_level(
    canonical: np.ndarray,
    bottle_mask: np.ndarray,
    previous_y: Optional[int],
    cfg: PreprocessConfig,
) -> tuple[Optional[int], float, np.ndarray]:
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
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


def center_inside_zone(center: tuple[float, float], shape: tuple[int, ...], zone: tuple[float, float, float, float]) -> bool:
    h, w = shape[:2]
    x1, y1, x2, y2 = zone
    return x1 * w <= center[0] <= x2 * w and y1 * h <= center[1] <= y2 * h


class PreprocessingPipeline:
    def __init__(self, video_path: Path, cfg: PreprocessConfig = CFG):
        self.video_path = Path(video_path)
        self.cfg = cfg
        self.background = build_temporal_median_background(self.video_path, cfg) if cfg.segmentation_mode == "temporal_median" else None
        self.segmenter = BottleSegmenter(self.background, cfg)
        self.pose_tracker = PoseTracker(cfg)
        self.level_tracker = ScalarTracker(cfg.liquid_level_alpha, cfg.liquid_level_max_missed)
        self.previous_measurement: Optional[dict[str, Any]] = None

    def reset(self) -> None:
        self.pose_tracker.reset()
        self.level_tracker.reset()
        self.previous_measurement = None

    def process(self, frame: np.ndarray, frame_idx: int, fps: float) -> dict[str, Any]:
        seg = self.segmenter.segment(frame)
        raw_pose = contour_pose(seg["contour"], frame.shape)
        reasons: list[str] = []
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
                h, w = frame.shape[:2]
                jump = np.linalg.norm(np.subtract(raw_pose["center"], self.previous_measurement["center"])) / math.hypot(w, h)
                angle_jump = abs(shortest_angle_delta(measured_angle, self.previous_measurement["angle"]))
                if jump > self.cfg.max_center_jump_ratio:
                    reasons.append("pose_center_jump")
                if angle_jump > self.cfg.max_angle_jump_deg:
                    reasons.append("pose_angle_jump")
            self.previous_measurement = {
                "center": raw_pose["center"], "angle": measured_angle,
            }

        # Chỉ reset ngay khi có detection chắc chắn ngoài zone; mất detection ngắn hạn vẫn được tracker xử lý.
        if raw_pose is not None and "outside_inspection_zone" in reasons:
            self.pose_tracker.reset()
            self.level_tracker.reset()
            self.previous_measurement = None
            tracked = None
        else:
            invalid_pose = any(reason in reasons for reason in {"angle_out_of_range", "bottle_clipped", "pose_center_jump", "pose_angle_jump"})
            tracked = self.pose_tracker.update(None if invalid_pose else measurement)
            if tracked is None:
                self.level_tracker.reset()
                self.previous_measurement = None

        result: dict[str, Any] = {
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


def letterbox(image: np.ndarray, width: int, height: int, background=(24, 24, 24)) -> np.ndarray:
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    h, w = image.shape[:2]
    scale = min(width / max(1, w), height / max(1, h))
    resized = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((height, width, 3), background, np.uint8)
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
    return canvas

# ========== END PHASE1_CORE ==========


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def config_fingerprint(cfg: PreprocessConfig) -> str:
    payload = {"config": asdict(cfg), "pipeline_source": PIPELINE_SOURCE_HASH,
               "version": PIPELINE_CACHE_VERSION}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def load_config(path: Optional[Path]) -> PreprocessConfig:
    cfg = PreprocessConfig()
    if path is None:
        return cfg
    loaded = json.loads(path.read_text(encoding="utf-8"))
    supported = {f.name for f in fields(PreprocessConfig)}
    unknown = set(loaded) - supported
    if unknown:
        print("[Config] Các trường bỏ qua:", ", ".join(sorted(unknown)))
    for name in supported & set(loaded):
        value = loaded[name]
        if isinstance(getattr(cfg, name), tuple):
            value = tuple(value)
        setattr(cfg, name, value)
    return cfg


def discover_dataset(root: Path) -> list[Path]:
    if not root.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục dataset: {root}")
    result = []
    for base, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in files:
            p = Path(base) / name
            if p.suffix.lower() in SUPPORTED_VIDEO_EXTS:
                result.append(p)
    return sorted(result, key=lambda p: p.relative_to(root).as_posix().lower())


def video_rel(path: Path, dataset: Path) -> str:
    try:
        return path.resolve().relative_to(dataset.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def video_id(path: Path, dataset: Path) -> str:
    rel = video_rel(path, dataset)
    return f"{path.stem}_{hashlib.sha256(rel.encode('utf-8')).hexdigest()[:10]}"


def annotation_path(path: Path, dataset: Path, annotations: Path, cfg: PreprocessConfig) -> Path:
    try:
        rel = path.resolve().relative_to(dataset.resolve())
        subdir = Path(*rel.parts[:-1])
    except ValueError:
        subdir = Path("external")
    stat = path.stat()
    identity = hashlib.sha256(f"{stat.st_size}:{stat.st_mtime_ns}".encode()).hexdigest()[:8]
    return annotations / subdir / (video_id(path, dataset) + "_cfg" + config_fingerprint(cfg)[:8] + "_v" + identity + ".json")


def cache_path(path: Path, dataset: Path, annotations: Path, cfg: PreprocessConfig) -> Path:
    return annotations / "_cache" / (video_id(path, dataset) + "_" + config_fingerprint(cfg)[:10] + ".jsonl")


def group_annotation_ranges(reviewed: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Gộp các frame KỀ NHAU có cùng nhãn để hiển thị trên timeline.

    Đây chỉ là view của dữ liệu; JSON vẫn lưu từng frame như trước.
    Các frame quality fail vẫn được hiển thị, với selected_count cho biết
    bao nhiêu frame trong khoảng đủ điều kiện benchmark.
    """
    indexed = []
    for key, data in reviewed.items():
        try:
            idx = int(key)
        except (TypeError, ValueError):
            continue
        label = data.get("label")
        kind = "positive" if label == 1 else ("negative" if label == 0 else "ignore")
        indexed.append((idx, kind, int(bool(data.get("selected", False)))))
    indexed.sort(key=lambda item: item[0])
    ranges: list[dict[str, Any]] = []
    for idx, kind, selected in indexed:
        if ranges and ranges[-1]["end"] + 1 == idx and ranges[-1]["kind"] == kind:
            ranges[-1]["end"] = idx
            ranges[-1]["selected_count"] += selected
        else:
            ranges.append({"start": idx, "end": idx, "kind": kind, "selected_count": selected})
    return ranges


def open_capture(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {path}. Kiểm tra codec MOV/HEVC, OpenCV hoặc thử MP4 lossless.")
    return cap


def video_info(path: Path, dataset: Path) -> dict[str, Any]:
    stat = path.stat()
    cap = open_capture(path)
    try:
        info = {
            "relative_path": video_rel(path, dataset),
            "file_size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "fps_nominal": float(cap.get(cv2.CAP_PROP_FPS) or 0),
            "frame_count_reported": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        cap.release()
    return info


# Only JSON-safe metadata; images are NEVER written to the annotation/cache files.
FRAME_METADATA_KEYS = (
    "frame_idx", "timestamp_ms", "bottle_detected", "bottle_id", "bottle_bbox",
    "bottle_center", "bottle_angle_deg", "bottle_visible_ratio",
    "smoothed_center", "smoothed_angle_deg", "smoothed_width", "smoothed_height",
    "tracking_confidence", "liquid_level_y", "liquid_level_confidence",
    "inside_inspection_zone", "quality_ok", "quality_reasons", "valid_area_ratio",
)


def extract_metadata(result: dict[str, Any], timestamp_ms: float) -> dict[str, Any]:
    record = {}
    for key in FRAME_METADATA_KEYS:
        v = result.get(key)
        if isinstance(v, np.generic):
            v = v.item()
        record[key] = v
    record["timestamp_ms"] = round(float(timestamp_ms), 3)
    affine = result.get("rotation_matrix")
    record["rotation_matrix"] = affine.tolist() if affine is not None else None
    return record


def metadata_expected_header(path: Path, dataset: Path, cfg: PreprocessConfig) -> dict[str, Any]:
    return {"record_type": "header", "cache_version": PIPELINE_CACHE_VERSION,
            "config_hash": config_fingerprint(cfg), "video": video_info(path, dataset)}


def load_cached_records(cache: Path, expected: dict[str, Any]) -> Optional[list[dict[str, Any]]]:
    if not cache.is_file():
        return None
    try:
        with cache.open("r", encoding="utf-8") as f:
            first = json.loads(next(f))
            if first != expected:
                return None
            records = [json.loads(line) for line in f if line.strip()]
        if not records:
            return None
        if any(r["frame_idx"] != i for i, r in enumerate(records)):
            return None
        return records
    except (OSError, ValueError, KeyError, StopIteration):
        return None


def scan_video(path: Path, dataset: Path, annotations: Path, cfg: PreprocessConfig,
               cancel: threading.Event, events: queue.Queue, force: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    header = metadata_expected_header(path, dataset, cfg)
    target = cache_path(path, dataset, annotations, cfg)
    if not force:
        cached = load_cached_records(target, header)
        if cached is not None:
            events.put(("progress", len(cached), len(cached), "Đã đọc cache preprocessing"))
            return cached, header["video"]

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".jsonl.part")
    cap = open_capture(path)
    pipeline = PreprocessingPipeline(path, cfg)
    fps = float(header["video"]["fps_nominal"]) or 30.0
    total = max(0, int(header["video"]["frame_count_reported"]))
    records = []
    events.put(("progress", 0, total, "Đang chạy Phase 1 trên toàn bộ video…"))
    try:
        with tmp.open("w", encoding="utf-8") as f:
            f.write(canonical_json(header) + "\n")
            idx = 0
            while True:
                if cancel.is_set():
                    raise InterruptedError("Đã hủy preprocessing")
                ok, frame = cap.read()
                if not ok:
                    break
                result = pipeline.process(frame, idx, fps)
                timestamp = float(cap.get(cv2.CAP_PROP_POS_MSEC))
                if timestamp <= 0 and idx > 0:
                    timestamp = 1000.0 * idx / fps
                record = extract_metadata(result, timestamp)
                f.write(canonical_json(record) + "\n")
                records.append(record)
                idx += 1
                if idx % 20 == 0:
                    events.put(("progress", idx, total, f"Preprocessing {idx}/{total or '?'} frame"))
        if not records:
            raise RuntimeError("Video không giải mã được frame nào. Kiểm tra codec OpenCV/FFmpeg.")
        os.replace(tmp, target)
        events.put(("progress", len(records), len(records), "Hoàn thành preprocessing"))
        return records, header["video"]
    finally:
        cap.release()
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def reconstruct_canonical(frame: np.ndarray, record: dict[str, Any],
                          cfg: PreprocessConfig, segmenter: BottleSegmenter) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct canonical bottle and liquid_roi directly from source frame + Phase1 metadata.

    Benchmark can reuse this function after loading an accepted frame record from JSON.
    """
    tw, th = cfg.canonical_bottle_width, cfg.canonical_bottle_height
    blank = np.zeros((th, tw, 3), np.uint8)
    center = record.get("smoothed_center")
    angle = record.get("smoothed_angle_deg")
    width = record.get("smoothed_width")
    height = record.get("smoothed_height")
    if center is None or angle is None or width is None or height is None:
        return blank.copy(), blank.copy()
    mask = segmenter.segment(frame)["mask"]
    pose = {"center": center, "angle": angle, "width": width, "height": height}
    aligned = align_canonical(frame, mask, pose, cfg)
    canonical = aligned["canonical_bottle"]
    level = record.get("liquid_level_y")
    if level is None:
        return canonical, blank.copy()
    valid, _weights, _extra, _ratio = create_liquid_masks(
        aligned["canonical_bottle_mask"], int(round(level)), cfg)
    roi = cv2.bitwise_and(canonical, canonical, mask=valid)
    return canonical, roi


def draw_source_overlay(frame: np.ndarray, record: dict[str, Any], cfg: PreprocessConfig) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    x1, y1, x2, y2 = cfg.inspection_zone
    cv2.rectangle(out, (round(w*x1), round(h*y1)), (round(w*x2), round(h*y2)), (255, 190, 0), 5)
    bbox = record.get("bottle_bbox")
    if bbox:
        x, y, bw, bh = map(int, bbox)
        cv2.rectangle(out, (x,y), (x+bw,y+bh), (40, 240, 50), 6)
    center = record.get("smoothed_center")
    if center:
        cx, cy = map(int, center)
        cv2.circle(out, (cx,cy), 12, (255,0,255), -1)
    flag = "QUALITY OK" if record.get("quality_ok") else "QUALITY FAIL"
    cv2.putText(out, f"FRAME {record['frame_idx']}   {flag}", (50,90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (30,200,30) if record.get("quality_ok") else (0,50,255), 4)
    return out


class PreviewWorker:
    """Video seeking/decoding happens on a background thread, not the Tk UI thread."""
    def __init__(self, path: Path, records: list[dict[str, Any]], cfg: PreprocessConfig,
                 events: queue.Queue, serial: int):
        self.path, self.records, self.cfg = path, records, cfg
        self.events, self.serial = events, serial
        self.requests: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def request(self, idx: int):
        self.requests.put(idx)

    def stop(self):
        self.cancel.set()
        self.requests.put(None)
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=10)

    def _run(self):
        cap = None
        try:
            cap = open_capture(self.path)
            background = build_temporal_median_background(self.path, self.cfg) if self.cfg.segmentation_mode == "temporal_median" else None
            segmenter = BottleSegmenter(background, self.cfg)
            while not self.cancel.is_set():
                try:
                    idx = self.requests.get(timeout=.15)
                except queue.Empty:
                    continue
                if idx is None:
                    break
                # Coalesce rapid clicks/slider changes: decode ONLY latest requested frame.
                while True:
                    try:
                        newer = self.requests.get_nowait()
                        if newer is None:
                            return
                        idx = newer
                    except queue.Empty:
                        break
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError(f"Không đọc được frame {idx} của {self.path.name}")
                rec = self.records[idx]
                canonical, roi = reconstruct_canonical(frame, rec, self.cfg, segmenter)
                original = draw_source_overlay(frame, rec, self.cfg)
                pictures = [letterbox(original, 650, 410), letterbox(canonical, 280, 410),
                            letterbox(roi, 280, 410)]
                rgb_images = [Image.fromarray(cv2.cvtColor(p, cv2.COLOR_BGR2RGB)) for p in pictures]
                self.events.put(("preview", self.serial, idx, rgb_images))
        except Exception as exc:
            self.events.put(("preview_error", self.serial, str(exc)))
        finally:
            if cap is not None:
                cap.release()


class AnnotationApp:
    def __init__(self, root: tk.Tk, dataset: Path, annotations: Path, cfg: PreprocessConfig, stride: int):
        self.root = root
        self.dataset = dataset.resolve()
        self.annotations = annotations.resolve()
        self.cfg = cfg
        self.cfg_hash = config_fingerprint(cfg)
        self.videos = discover_dataset(self.dataset)
        self.video_map = {video_rel(v, self.dataset): v for v in self.videos}
        self.events: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.scan_thread = None
        self.reader: Optional[PreviewWorker] = None
        self.serial = 0
        self.busy = False
        self.current: Optional[Path] = None
        self.records: list[dict[str, Any]] = []
        self.info: dict[str, Any] = {}
        self.reviewed: dict[str, dict[str, Any]] = {}
        self.frame_idx = 0
        self.step = tk.IntVar(value=max(1, stride))
        self.auto_skip = tk.BooleanVar(value=True)
        self.allow_bad = tk.BooleanVar(value=False)
        self.video_choice = tk.StringVar(value=next(iter(self.video_map), ""))
        self.goto_idx = tk.StringVar(value="0")
        self.range_start = tk.StringVar(value="0")
        self.range_end = tk.StringVar(value="0")
        self.progress_text = tk.StringVar(value="Chọn video để bắt đầu.")
        self.status_text = tk.StringVar(value="Chưa mở video")
        self.score_text = tk.StringVar(value="Chưa có nhãn")
        self.show_info = tk.StringVar(value="")
        self.regions_summary = tk.StringVar(value="Chưa có khoảng frame nào được gán nhãn")
        self.annotation_ranges: list[dict[str, Any]] = []
        self.timeline_cursor_item: Optional[int] = None
        self.pics: list[Optional[ImageTk.PhotoImage]] = [None,None,None]
        self._construct()
        self.root.after(80, self._poll)
        self.root.protocol("WM_DELETE_WINDOW", self._close)

    def _construct(self):
        self.root.title("NCKH — Duyệt frame / gán nhãn dị vật (Phase 1)")
        self.root.minsize(1040, 760)
        self.root.geometry("1420x950")
        self.root.configure(bg="#e9edf2")
        panel = ttk.Frame(self.root, padding=10)
        panel.pack(fill="both", expand=True)
        line1 = ttk.Frame(panel)
        line1.pack(fill="x", pady=(0,8))
        ttk.Label(line1, text="Video:").pack(side="left")
        self.video_combo = ttk.Combobox(line1, textvariable=self.video_choice, values=list(self.video_map),
                                        width=65, state="readonly")
        self.video_combo.pack(side="left", fill="x", expand=True, padx=7)
        ttk.Button(line1, text="Mở video", command=self.open_selected).pack(side="left", padx=3)
        ttk.Button(line1, text="Chọn file khác…", command=self.select_file).pack(side="left", padx=3)
        ttk.Button(line1, text="Tạo lại cache", command=lambda: self.open_selected(force=True)).pack(side="left", padx=3)
        ttk.Button(line1, text="Hủy xử lý", command=self.cancel_scan).pack(side="left", padx=3)

        line2 = ttk.Frame(panel)
        line2.pack(fill="x", pady=(0,8))
        ttk.Label(line2, text="Khoảng cách frame:").pack(side="left")
        step_spin = ttk.Spinbox(line2, from_=1, to=10000, width=8, textvariable=self.step,
                                command=self._save_stride, validate="key")
        step_spin.pack(side="left", padx=(7,3))
        step_spin.bind("<FocusOut>", lambda e:self._save_stride())
        step_spin.bind("<Return>", lambda e:self._save_stride())
        ttk.Label(line2, text="(ví dụ 10 = nhảy 10 frame mỗi lần)").pack(side="left", padx=4)
        ttk.Checkbutton(line2, text="Bỏ qua frame lỗi quality gate", variable=self.auto_skip).pack(side="left", padx=15)
        ttk.Checkbutton(line2, text="Cho phép chọn frame quality fail", variable=self.allow_bad).pack(side="left", padx=8)

        self.progressbar = ttk.Progressbar(panel, mode="determinate")
        self.progressbar.pack(fill="x")
        ttk.Label(panel, textvariable=self.progress_text).pack(anchor="w", pady=(2,7))

        images = ttk.Frame(panel)
        images.pack(fill="both", expand=True)
        self.preview_labels = []
        for col,title,weight in [(0,"1. Gốc + bbox",3),(1,"2. Chai canonical",1),(2,"3. Liquid ROI (model input)",1)]:
            area = ttk.LabelFrame(images, text=title, padding=4)
            area.grid(row=0,column=col, sticky="nsew",padx=4)
            lbl=tk.Label(area, text="Chọn một video", bg="#20242b", fg="#eeeeee", height=12)
            lbl.pack(fill="both", expand=True)
            self.preview_labels.append(lbl)
            images.columnconfigure(col,weight=weight)
        images.rowconfigure(0,weight=1)
        ttk.Label(panel, textvariable=self.show_info, wraplength=1260).pack(anchor="w",pady=(8,0))

        navigation = ttk.Frame(panel)
        navigation.pack(fill="x", pady=(10,4))
        ttk.Button(navigation, text="⏮ Đầu", command=lambda: self.goto(0)).pack(side="left",padx=3)
        ttk.Button(navigation, text="◀ Trước", command=lambda: self.move(-1)).pack(side="left",padx=3)
        ttk.Button(navigation, text="Sau ▶", command=lambda: self.move(1)).pack(side="left",padx=3)
        ttk.Button(navigation, text="Cuối ⏭", command=lambda: self.goto(len(self.records)-1)).pack(side="left",padx=3)
        ttk.Label(navigation, text="Tới frame:").pack(side="left",padx=(20,4))
        goto_ent = ttk.Entry(navigation, textvariable=self.goto_idx, width=9)
        goto_ent.pack(side="left",padx=(0,3))
        goto_ent.bind("<Return>", lambda e:self.goto_entry())
        ttk.Button(navigation, text="Đi", command=self.goto_entry).pack(side="left")
        self.seek = tk.Scale(panel,from_=0,to=1,orient="horizontal",showvalue=False,resolution=1,
                             highlightthickness=0,length=500)
        self.seek.pack(fill="x")
        self.seek.bind("<ButtonRelease-1>",lambda e:self.goto(int(self.seek.get())))
        self.seek.bind("<KeyRelease>",lambda e:self.goto(int(self.seek.get())))

        labels = ttk.Frame(panel)
        labels.pack(fill="x",pady=7)
        ttk.Button(labels,text="A — Có dị vật [1]",command=lambda:self.label_frame(1)).pack(side="left",padx=4)
        ttk.Button(labels,text="S — Không có dị vật [0]",command=lambda:self.label_frame(0)).pack(side="left",padx=4)
        ttk.Button(labels,text="D — Bỏ qua [ignore]",command=lambda:self.label_frame("ignore")).pack(side="left",padx=4)
        ttk.Button(labels,text="X — Xóa nhãn",command=lambda:self.label_frame(None)).pack(side="left",padx=4)
        ttk.Button(labels,text="Ctrl+S — Lưu JSON",command=self.save).pack(side="right",padx=4)

        batch = ttk.LabelFrame(panel, text="Gán nhãn hàng loạt theo khoảng frame A → B", padding=8)
        batch.pack(fill="x", pady=(2, 6))
        ttk.Label(batch, text="A:").pack(side="left")
        start_ent = ttk.Entry(batch, textvariable=self.range_start, width=8)
        start_ent.pack(side="left", padx=(4, 6))
        ttk.Button(batch, text="Lấy frame hiện tại", command=lambda: self.set_range_boundary("start")).pack(side="left", padx=(0, 10))
        ttk.Label(batch, text="B:").pack(side="left")
        end_ent = ttk.Entry(batch, textvariable=self.range_end, width=8)
        end_ent.pack(side="left", padx=(4, 6))
        ttk.Button(batch, text="Lấy frame hiện tại", command=lambda: self.set_range_boundary("end")).pack(side="left", padx=(0, 10))
        ttk.Button(batch, text="Áp dụng Có dị vật", command=lambda: self.apply_range_label(1)).pack(side="left", padx=3)
        ttk.Button(batch, text="Áp dụng Không có", command=lambda: self.apply_range_label(0)).pack(side="left", padx=3)
        ttk.Button(batch, text="Áp dụng Bỏ qua", command=lambda: self.apply_range_label("ignore")).pack(side="left", padx=3)
        ttk.Button(batch, text="Xóa nhãn đoạn", command=lambda: self.apply_range_label(None)).pack(side="left", padx=3)

        # Timeline + danh sách khoảng nhãn, tự tạo lại từ self.reviewed khi lưu/đọc JSON.
        regions_frame = ttk.LabelFrame(panel, text="Các khoảng frame đã đánh dấu", padding=(8, 6))
        regions_frame.pack(fill="x", pady=(3, 7))
        legend = ttk.Frame(regions_frame)
        legend.pack(fill="x", pady=(0, 4))
        for swatch, name in (("#ef6666", "Có dị vật [1]"),
                             ("#b7e7b7", "Không có dị vật [0]"),
                             ("#f4d08c", "Bỏ qua"),
                             ("#b9c0c7", "Chưa đánh dấu")):
            tk.Label(legend, text="  ", bg=swatch, relief="solid", bd=1).pack(side="left", padx=(0, 4))
            ttk.Label(legend, text=name).pack(side="left", padx=(0, 13))
        ttk.Label(legend, textvariable=self.regions_summary).pack(side="right")

        self.timeline_canvas = tk.Canvas(
            regions_frame, height=36, bg="#b9c0c7", bd=0, highlightthickness=1,
            highlightbackground="#858e97", cursor="hand2",
        )
        self.timeline_canvas.pack(fill="x", pady=(0, 6))
        self.timeline_canvas.bind("<Configure>", lambda _event: self._draw_timeline())
        self.timeline_canvas.bind("<Button-1>", self._timeline_click)

        tree_frame = ttk.Frame(regions_frame)
        tree_frame.pack(fill="x")
        self.regions_tree = ttk.Treeview(
            tree_frame, columns=("interval", "label", "count", "accepted"),
            show="headings", height=4, selectmode="browse",
        )
        for col, title, size, anchor in (
            ("interval", "Khoảng frame (A – B)", 190, "w"),
            ("label", "Nhãn", 240, "w"),
            ("count", "Số frame", 95, "center"),
            ("accepted", "Được benchmark", 130, "center"),
        ):
            self.regions_tree.heading(col, text=title)
            self.regions_tree.column(col, width=size, minwidth=65, anchor=anchor, stretch=col in ("interval", "label"))
        self.regions_tree.tag_configure("positive", background="#ffe0e0", foreground="#851b1b")
        self.regions_tree.tag_configure("negative", background="#e0f5e1", foreground="#1e682d")
        self.regions_tree.tag_configure("ignore", background="#fff1d3", foreground="#876110")
        scroller = ttk.Scrollbar(tree_frame, orient="vertical", command=self.regions_tree.yview)
        self.regions_tree.configure(yscrollcommand=scroller.set)
        self.regions_tree.pack(side="left", fill="x", expand=True)
        scroller.pack(side="right", fill="y")
        self.regions_tree.bind("<Double-1>", self._go_to_region)
        ttk.Label(
            regions_frame,
            text="Bấm trên thanh màu để tới frame; nhấp đúp một dòng để đến đầu khoảng. "
                 "Màu thể hiện NHÃN đã gán; cột 'Được benchmark' cho biết số frame vượt quality gate.",
            foreground="#555555",
        ).pack(anchor="w", pady=(4, 0))

        ttk.Label(panel,textvariable=self.status_text,wraplength=1200).pack(anchor="w")
        ttk.Label(panel,textvariable=self.score_text,wraplength=1200).pack(anchor="w",pady=(4,0))
        ttk.Label(panel,text="Phím: ← / → đổi frame theo khoảng cách; A có dị vật; S không có; D bỏ qua; X xóa nhãn. Dùng khung A→B để gán hàng loạt toàn bộ một đoạn video.",
                  foreground="#555555").pack(anchor="w",pady=(5,0))
        self.root.bind("<KeyPress>",self._keypress)

    def _keypress(self, event):
        if isinstance(event.widget,(tk.Entry,ttk.Entry,ttk.Combobox,ttk.Spinbox,ttk.Treeview)):
            return
        if (event.state & 0x4) and event.keysym.lower()=="s":
            self.save();return "break"
        match event.keysym.lower():
            case "left": self.move(-1)
            case "right": self.move(1)
            case "a": self.label_frame(1)
            case "s": self.label_frame(0)
            case "d": self.label_frame("ignore")
            case "x": self.label_frame(None)
            case _: return
        return "break"

    def _save_stride(self):
        try:
            n=int(self.step.get())
            if n<1 or n>10000: raise ValueError
        except (ValueError,tk.TclError):
            self.step.set(10)
        if self.current and not self.busy:
            self.save()

    def select_file(self):
        if self.busy:
            messagebox.showwarning("Đang xử lý", "Đợi xử lý xong hoặc hủy trước.")
            return
        name=filedialog.askopenfilename(initialdir=str(self.dataset),
                                        filetypes=[("Video", "*.mov *.MOV *.mp4 *.MP4 *.avi *.mkv"),("Tất cả", "*.*")])
        if not name: return
        p=Path(name).resolve()
        rel=video_rel(p,self.dataset)
        self.video_map[rel]=p
        self.video_combo.configure(values=list(self.video_map))
        self.video_choice.set(rel)
        self.open_selected()

    def open_selected(self,force=False):
        if self.busy:
            messagebox.showwarning("Đang xử lý", "Hãy đợi xử lý xong hoặc hủy trước.")
            return
        path=self.video_map.get(self.video_choice.get())
        if path is None or not path.exists():
            messagebox.showerror("Video", "Không tìm thấy video được chọn")
            return
        if self.reader:
            self.reader.stop()
            self.reader=None
        self.serial+=1
        self.records=[]
        self.current=path
        self.info={}
        self.reviewed={}
        self._refresh_annotation_regions()
        self.busy=True
        self.cancel=threading.Event()
        self.progress_text.set("Đang kiểm tra cache / chạy Phase 1…")
        self.progressbar["value"]=0
        self.show_info.set("")
        for lbl in self.preview_labels:
            lbl.configure(image="",text="Đang chuẩn bị video…")
        serial=self.serial
        def worker():
            try:
                rec,info=scan_video(path,self.dataset,self.annotations,self.cfg,self.cancel,self.events,force=force)
                self.events.put(("ready",serial,rec,info))
            except InterruptedError:
                self.events.put(("cancelled",serial))
            except Exception as e:
                self.events.put(("scan_error",serial,str(e)))
        self.scan_thread=threading.Thread(target=worker,daemon=True)
        self.scan_thread.start()

    def cancel_scan(self):
        if self.busy:
            self.cancel.set()
            self.progress_text.set("Đã yêu cầu hủy; đợi frame hiện tại giải mã xong…")

    def _load_annotation(self):
        path=annotation_path(self.current,self.dataset,self.annotations,self.cfg)
        if not path.is_file(): return
        try:
            obj=json.loads(path.read_text(encoding="utf-8"))
            source=obj.get("source_video",{})
            if source.get("relative_path") != self.info.get("relative_path"):
                self.progress_text.set("CẢNH BÁO: JSON không khớp đường dẫn nguồn; không đọc nhãn cũ")
                return
            if (source.get("file_size_bytes") != self.info.get("file_size_bytes") or
                source.get("mtime_ns") != self.info.get("mtime_ns") or
                obj.get("preprocess_config_hash") != self.cfg_hash):
                self.progress_text.set("CẢNH BÁO: Video/cấu hình đã thay đổi. Nhãn cũ không được tự động nạp.")
                return
            self.reviewed={str(r["frame_idx"]):r for r in obj.get("frames",[]) if "frame_idx" in r}
            if isinstance(obj.get("sample_stride"),int) and obj["sample_stride"]>=1:
                self.step.set(obj["sample_stride"])
        except (OSError,ValueError,KeyError) as e:
            messagebox.showwarning("JSON",f"Không đọc được annotation: {e}")

    def _poll(self):
        try:
            for _ in range(15):
                try: event=self.events.get_nowait()
                except queue.Empty:break
                name=event[0]
                if name=="progress":
                    _,idx,total,text=event
                    self.progressbar["maximum"]=max(1,total)
                    self.progressbar["value"]=idx
                    self.progress_text.set(text)
                elif name=="ready":
                    _,serial,records,info=event
                    if serial!=self.serial:continue
                    self.records,self.info=records,info
                    self.busy=False
                    self._load_annotation()
                    self._refresh_annotation_regions()
                    self.seek.config(to=max(0,len(records)-1))
                    self.reader=PreviewWorker(self.current,records,self.cfg,self.events,self.serial)
                    self.progress_text.set(f"Sẵn sàng: {len(records)} frame — nhãn JSON lưu trong {self.annotations}")
                    first=next((i for i,r in enumerate(records) if r.get("quality_ok")),0)
                    self.goto(first,allow_bad=True)
                elif name=="cancelled":
                    if event[1]!=self.serial:continue
                    self.busy=False
                    self.progress_text.set("Đã hủy, không lưu cache chưa hoàn thành")
                elif name=="scan_error":
                    if event[1]!=self.serial:continue
                    self.busy=False
                    self.progress_text.set("Lỗi xử lý — " + event[2])
                    messagebox.showerror("Preprocessing",event[2])
                elif name=="preview":
                    _,serial,idx,images=event
                    if serial!=self.serial or idx!=self.frame_idx:continue
                    for i,(lbl,img) in enumerate(zip(self.preview_labels,images)):
                        tkimg=ImageTk.PhotoImage(img)
                        self.pics[i]=tkimg
                        lbl.configure(image=tkimg,text="")
                elif name=="preview_error":
                    if event[1]!=self.serial:continue
                    self.progress_text.set("Lỗi xem frame: "+event[2])
        finally:
            self.root.after(80,self._poll)

    def _step_int(self)->int:
        try: return max(1,min(10000,int(self.step.get())))
        except (ValueError,tk.TclError):return 10

    def move(self,direction:int):
        if not self.records:return
        increment=self._step_int()*direction
        target=max(0,min(len(self.records)-1,self.frame_idx+increment))
        if self.auto_skip.get() and direction:
            while 0<=target<len(self.records) and not self.records[target].get("quality_ok"):
                target+=direction*self._step_int()
            if target<0 or target>=len(self.records):
                self.progress_text.set("Đã hết frame đạt quality gate theo hướng di chuyển.")
                return
        self.goto(target,allow_bad=True)

    def goto(self,idx:int,allow_bad:bool=False):
        if not self.records or self.busy:return
        idx=max(0,min(len(self.records)-1,int(idx)))
        if not allow_bad and self.auto_skip.get() and not self.records[idx].get("quality_ok"):
            idx=next((i for i in range(idx,len(self.records)) if self.records[i].get("quality_ok")),idx)
        self.frame_idx=idx
        self.goto_idx.set(str(idx))
        self.seek.set(idx)
        self.status_update()
        self._draw_timeline_cursor()
        if self.reader:self.reader.request(idx)

    def goto_entry(self):
        try: self.goto(int(self.goto_idx.get()),allow_bad=True)
        except ValueError:messagebox.showwarning("Frame","Vui lòng nhập số frame nguyên")

    def status_update(self):
        if not self.records:return
        rec=self.records[self.frame_idx]
        obj=self.reviewed.get(str(self.frame_idx))
        curr="Chưa gán"
        if obj:
            curr={0:"KHÔNG CÓ DỊ VẬT",1:"CÓ DỊ VẬT",None:"BỎ QUA"}.get(obj.get("label"),"Chưa gán")
            if obj.get("selected") is False:curr+=" (không benchmark)"
        reasons=", ".join(rec.get("quality_reasons") or []) or "accepted"
        fps=self.info.get("fps_nominal") or 0
        secs=rec["timestamp_ms"]/1000
        self.status_text.set(
            f"Frame {self.frame_idx}/{len(self.records)-1} | time={secs:.3f}s | fps danh nghĩa={fps:.3f} | "
            f"quality={'OK' if rec.get('quality_ok') else 'FAIL'} ({reasons}) | nhãn: {curr}"
        )
        n_pos=sum(x.get("label")==1 and x.get("selected") for x in self.reviewed.values())
        n_neg=sum(x.get("label")==0 and x.get("selected") for x in self.reviewed.values())
        n_skip=sum(not x.get("selected") for x in self.reviewed.values())
        self.score_text.set(f"Đã review {len(self.reviewed)} frame | Dùng benchmark: có dị vật={n_pos}, "
                            f"không có dị vật={n_neg} | Bỏ qua/quality fail={n_skip} | Khoảng cách={self._step_int()}")
        self.show_info.set("Preview đọc từ MOV gốc; ảnh hiển thị đã thu nhỏ. Tọa độ crop, góc, liquid_level trong JSON "
                           "theo preprocessing Phase 1. Frame lỗi quality sẽ không được chọn cho benchmark, trừ khi bật override.")

    def _refresh_annotation_regions(self):
        """Vẽ lại timeline và danh sách sau khi nội dung annotation thay đổi."""
        self.annotation_ranges = group_annotation_ranges(self.reviewed)
        self.regions_tree.delete(*self.regions_tree.get_children())
        display_name = {
            "positive": "Có dị vật [1]",
            "negative": "Không có dị vật [0]",
            "ignore": "Bỏ qua [ignore]",
        }
        for i, item in enumerate(self.annotation_ranges):
            a, b = item["start"], item["end"]
            count = b - a + 1
            self.regions_tree.insert(
                "", "end", iid=str(i), tags=(item["kind"],),
                values=(f"{a} – {b}", display_name[item["kind"]],
                        count, f"{item['selected_count']} / {count}"),
            )
        total = len(self.records)
        reviewed_count = len(self.reviewed)
        if total:
            self.regions_summary.set(
                f"Đã đánh dấu {reviewed_count}/{total} frame • {len(self.annotation_ranges)} khoảng"
            )
        else:
            self.regions_summary.set("Chưa mở video")
        self._draw_timeline()

    def _draw_timeline(self):
        """Thanh màu theo toàn bộ số frame, vùng chưa gán giữ màu xám."""
        canvas = self.timeline_canvas
        canvas.delete("all")
        self.timeline_cursor_item = None
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        total = len(self.records)
        if total < 1:
            canvas.create_text(width // 2, height // 2, text="Chưa có dữ liệu frame",
                               fill="#374151", font=("Segoe UI", 10))
            return
        canvas.create_rectangle(0, 0, width, height, fill="#b9c0c7", outline="")
        colors = {"positive": "#ef6666", "negative": "#b7e7b7", "ignore": "#f4d08c"}
        for item in self.annotation_ranges:
            x1 = int(item["start"] * width / total)
            x2 = max(x1 + 1, int((item["end"] + 1) * width / total))
            canvas.create_rectangle(x1, 0, min(width, x2), height,
                                    fill=colors[item["kind"]], outline="")
        self._draw_timeline_cursor()

    def _draw_timeline_cursor(self):
        canvas = self.timeline_canvas
        if self.timeline_cursor_item is not None:
            canvas.delete(self.timeline_cursor_item)
            self.timeline_cursor_item = None
        if not self.records:
            return
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        x = int((self.frame_idx + 0.5) * width / len(self.records))
        self.timeline_cursor_item = canvas.create_line(
            x, 0, x, height, fill="#17212b", width=2, tags="playhead")

    def _timeline_click(self, event):
        if not self.records or self.busy:
            return
        width = max(1, self.timeline_canvas.winfo_width())
        idx = min(len(self.records) - 1, max(0, int(event.x / width * len(self.records))))
        self.goto(idx, allow_bad=True)

    def _go_to_region(self, _event):
        selected = self.regions_tree.selection()
        if not selected or not self.records or self.busy:
            return
        region_idx = int(selected[0])
        if 0 <= region_idx < len(self.annotation_ranges):
            self.goto(self.annotation_ranges[region_idx]["start"], allow_bad=True)

    def _build_review_record(self, rec, label):
        accepted=(label in (0,1) and (rec.get("quality_ok") or self.allow_bad.get()))
        return {
            "frame_idx":rec["frame_idx"],
            "timestamp_ms":rec.get("timestamp_ms"),
            "label":label if label in (0,1) else None,
            "status":"positive" if label==1 else ("negative" if label==0 else "ignore"),
            "selected":bool(accepted),
            "quality_gate_override":bool(accepted and not rec.get("quality_ok")),
            "quality_ok":bool(rec.get("quality_ok")),
            "quality_reasons":rec.get("quality_reasons",[]),
            "bottle_bbox_xywh":rec.get("bottle_bbox"),
            "smoothed_center":rec.get("smoothed_center"),
            "smoothed_angle_deg":rec.get("smoothed_angle_deg"),
            "smoothed_width":rec.get("smoothed_width"),
            "smoothed_height":rec.get("smoothed_height"),
            "rotation_matrix":rec.get("rotation_matrix"),
            "liquid_level_y":rec.get("liquid_level_y"),
            "valid_area_ratio":rec.get("valid_area_ratio"),
            "reviewed_at_utc":utc_now(),
        }

    def label_frame(self,label):
        if not self.records or self.busy:return
        key=str(self.frame_idx)
        if label is None:
            self.reviewed.pop(key,None)
        else:
            rec=self.records[self.frame_idx]
            self.reviewed[key]=self._build_review_record(rec, label)
        self.save(silent=True)
        self._refresh_annotation_regions()
        self.status_update()

    def set_range_boundary(self, which:str):
        if which=="start":
            self.range_start.set(str(self.frame_idx))
        else:
            self.range_end.set(str(self.frame_idx))

    def apply_range_label(self, label):
        if not self.records or self.busy:return
        try:
            a=int(self.range_start.get())
            b=int(self.range_end.get())
        except ValueError:
            messagebox.showwarning("Khoảng frame", "Hãy nhập số nguyên cho A và B")
            return
        lo=max(0, min(a,b))
        hi=min(len(self.records)-1, max(a,b))
        if lo>hi:
            messagebox.showwarning("Khoảng frame", "Khoảng A → B không hợp lệ")
            return
        touched=0
        selected_cnt=0
        for idx in range(lo, hi+1):
            key=str(idx)
            if label is None:
                if key in self.reviewed:
                    self.reviewed.pop(key,None)
                    touched+=1
                continue
            rec=self.records[idx]
            item=self._build_review_record(rec, label)
            self.reviewed[key]=item
            touched+=1
            selected_cnt += int(bool(item.get("selected")))
        self.save(silent=True)
        self._refresh_annotation_regions()
        self.frame_idx=lo
        self.goto_idx.set(str(lo))
        self.seek.set(lo)
        self.status_update()
        self._draw_timeline_cursor()
        if self.reader:
            self.reader.request(lo)
        if label is None:
            self.progress_text.set(f"Đã xóa nhãn hàng loạt cho {touched} frame trong đoạn {lo} → {hi}")
        else:
            status = "có dị vật" if label==1 else ("không có dị vật" if label==0 else "bỏ qua")
            self.progress_text.set(
                f"Đã áp dụng nhãn '{status}' cho {touched} frame trong đoạn {lo} → {hi}. "
                f"Trong đó {selected_cnt} frame đủ điều kiện đưa vào benchmark."
            )

    def save(self,silent=False):
        if self.current is None or not self.info:return
        out=annotation_path(self.current,self.dataset,self.annotations,self.cfg)
        out.parent.mkdir(parents=True,exist_ok=True)
        frames=[self.reviewed[k] for k in sorted(self.reviewed,key=lambda t:int(t))]
        obj={
            "schema_version":1,
            "schema_notes":"label: 1=foreign object visible in liquid ROI, 0=not visible, null=ignore; "
                           "selected=true is eligible for benchmark; unreviewed frames are absent.",
            "source_video":self.info,
            "frame_index_base":0,
            "sample_stride":self._step_int(),
            "preprocess_method":"Phase1 temporal tracker + canonical bottle + liquid ROI",
            "preprocess_config":asdict(self.cfg),
            "preprocess_config_hash":self.cfg_hash,
            "preprocess_source_hash":PIPELINE_SOURCE_HASH,
            "cache_jsonl_relative":cache_path(self.current,self.dataset,self.annotations,self.cfg).relative_to(self.annotations).as_posix(),
            "updated_at_utc":utc_now(),
            "frames":frames,
        }
        tmp=out.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding="utf-8")
        os.replace(tmp,out)
        if not silent:
            self.progress_text.set(f"Đã lưu JSON: {out}")

    def _close(self):
        self.cancel.set()
        if self.reader:self.reader.stop()
        if self.scan_thread and self.scan_thread.is_alive():
            self.scan_thread.join(timeout=10)
        if self.current and self.info:
            try:self.save(silent=True)
            except OSError:pass
        self.root.destroy()


def main():
    parser=argparse.ArgumentParser(description="Duyệt frame MOV gốc + Phase1 ROI, gán nhãn và lưu JSON")
    root_default=Path(__file__).resolve().parent
    parser.add_argument("--dataset",type=Path,default=root_default/"data",help="Folder chứa các nhóm video")
    parser.add_argument("--annotations",type=Path,default=root_default/"annotations",help="Thư mục JSON + cache")
    parser.add_argument("--config",type=Path,help="JSON config Phase 1 (mặc định dùng config của notebook 01)")
    parser.add_argument("--stride",type=int,default=10,help="Số frame nhảy mỗi lần (có thể chỉnh trực tiếp trong giao diện)")
    parser.add_argument("--precompute",type=Path,help="Chỉ chạy preprocessing/cache cho một video, không mở giao diện")
    args=parser.parse_args()
    cfg=load_config(args.config)
    if args.precompute:
        events=queue.Queue()
        records,info=scan_video(args.precompute.resolve(),args.dataset.resolve(),
                                args.annotations.resolve(),cfg,threading.Event(),events)
        print(f"\nĐã cache {len(records)} frame, video: {info['relative_path']}")
        print("Cache:",cache_path(args.precompute.resolve(),args.dataset.resolve(),args.annotations.resolve(),cfg))
        return
    root=tk.Tk()
    try:
        AnnotationApp(root,args.dataset,args.annotations,cfg,args.stride)
    except Exception as e:
        root.destroy()
        raise SystemExit(f"Không thể mở annotator: {e}") from e
    root.mainloop()


if __name__=="__main__":
    main()
