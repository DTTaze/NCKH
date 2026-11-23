"""
Phase 2 Visualization and Debug Overlay Utilities.

Provides side-by-side debug panels, raw heatmaps, masked overlays, and candidate annotations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from ..phase1.adapter import write_image


def create_heatmap_overlay(
    image_bgr: np.ndarray,
    anomaly_map: np.ndarray,
    inspectable_mask: Optional[np.ndarray] = None,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_TURBO,
    max_val: Optional[float] = None,
) -> np.ndarray:
    """
    Generate colored heatmap blended over the BGR image strictly within the inspectable mask.
    """
    h, w = image_bgr.shape[:2]
    norm_map = anomaly_map.copy()

    if inspectable_mask is not None:
        norm_map[inspectable_mask == 0] = 0.0

    if max_val is None or max_val <= 0:
        val_max = float(np.max(norm_map)) if norm_map.size else 1.0
        val_max = max(val_max, 1e-4)
    else:
        val_max = float(max_val)

    scaled = np.clip(norm_map / val_max * 255.0, 0, 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(scaled, colormap)

    # Blend
    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, heatmap_colored, alpha, 0)

    # Outside inspectable mask: keep original image
    if inspectable_mask is not None:
        outside = inspectable_mask == 0
        blended[outside] = image_bgr[outside]

    return blended


def create_raw_heatmap(
    raw_anomaly_map: np.ndarray,
    colormap: int = cv2.COLORMAP_TURBO,
    max_val: Optional[float] = None,
) -> np.ndarray:
    """
    Creates an unmasked raw heatmap visualization for receptive field & border artifact review.
    """
    if max_val is None or max_val <= 0:
        val_max = float(np.max(raw_anomaly_map)) if raw_anomaly_map.size else 1.0
        val_max = max(val_max, 1e-4)
    else:
        val_max = float(max_val)

    scaled = np.clip(raw_anomaly_map / val_max * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(scaled, colormap)


def draw_candidates(
    image_bgr: np.ndarray,
    candidates: List[Dict[str, Any]],
    color: Tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw candidate bounding boxes and peak score text on image.
    """
    annotated = image_bgr.copy()
    for c in candidates:
        x1, y1, x2, y2 = c["bbox"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        label = f"{c['peak_score']:.1f} (a:{c['area']})"
        label_width, label_height = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1
        )[0]
        text_x = max(0, min(x1, annotated.shape[1] - label_width - 2))
        text_y = max(label_height + 2, min(max(12, y1 - 4), annotated.shape[0] - 2))
        cv2.putText(
            annotated,
            label,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            color,
            1,
            cv2.LINE_AA,
        )
    return annotated


def create_debug_panel(
    image_bgr: np.ndarray,
    valid_mask: np.ndarray,
    anomaly_map: np.ndarray,
    candidates: List[Dict[str, Any]],
    title: str = "",
    score: float = 0.0,
    threshold: float = 0.0,
    raw_anomaly_map: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Create a 3 or 4-panel horizontal visualization:
    [1. Original ROI] | [2. Raw Heatmap if provided] | [3. Masked Overlay] | [4. Candidates]
    """
    h, w = image_bgr.shape[:2]

    # Panel 1: Original with title and status
    p1 = image_bgr.copy()
    is_anomaly = score >= threshold
    color = (0, 0, 255) if is_anomaly else (0, 220, 0)
    status_str = f"PRED: {'ANOMALY' if is_anomaly else 'NORMAL'}"

    cv2.putText(p1, title[:30], (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(p1, f"Score: {score:.2f} (Th: {threshold:.2f})", (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)
    cv2.putText(p1, status_str, (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    panels = [p1]

    # Panel 2: Raw Heatmap if provided
    if raw_anomaly_map is not None:
        p_raw = create_raw_heatmap(raw_anomaly_map)
        cv2.putText(p_raw, "Raw Anomaly Map", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(p_raw)

    # Panel 3: Masked Overlay
    p_overlay = create_heatmap_overlay(image_bgr, anomaly_map, inspectable_mask=valid_mask)
    cv2.putText(p_overlay, "Masked Heatmap", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    panels.append(p_overlay)

    # Panel 4: Candidates
    p_cand = draw_candidates(image_bgr, candidates)
    cv2.putText(p_cand, f"Candidates: {len(candidates)}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
    panels.append(p_cand)

    sep = np.full((h, 4, 3), 40, dtype=np.uint8)
    combined_panels = []
    for i, p in enumerate(panels):
        combined_panels.append(p)
        if i < len(panels) - 1:
            combined_panels.append(sep)

    return np.hstack(combined_panels)
