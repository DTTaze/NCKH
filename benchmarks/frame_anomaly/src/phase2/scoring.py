"""
Phase 2 Pooling and Candidate Localization Scoring.

Implements Milestone F1 and G1:
- Anomaly score pooling: max (primary locked), mean_top_1pct, mean_top_k
- Uninspectable status handling when inspectable area is 0
- Candidate connected components extraction with min_area ablation (min_area=15 vs 1)
- Mask coverage calculation
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def pool_anomaly_map(
    anomaly_map: np.ndarray,
    inspectable_mask: np.ndarray,
    primary: str = "max",
    top_k: int = 50,
    top_pct: float = 0.01,
) -> Dict[str, Any]:
    """
    Pools pixel anomaly scores strictly over valid and inspectable pixels.
    If no valid pixels exist, returns uninspectable status.
    """
    h, w = anomaly_map.shape[:2]
    total_pixels = h * w
    valid_pixels = anomaly_map[inspectable_mask > 0]
    n_valid = int(valid_pixels.size)
    mask_coverage = float(n_valid / total_pixels) if total_pixels > 0 else 0.0

    if n_valid == 0:
        return {
            "status": "uninspectable",
            "score_primary": None,
            "score_max": None,
            "score_top_pct": None,
            "score_top_k": None,
            "valid_pixel_count": 0,
            "mask_coverage": 0.0,
        }

    # Sort valid pixels descending
    sorted_vals = np.sort(valid_pixels)[::-1]

    score_max = float(sorted_vals[0])

    k_pct = max(1, int(round(n_valid * top_pct)))
    score_top_pct = float(np.mean(sorted_vals[:k_pct]))

    k_actual = min(n_valid, top_k)
    score_top_k = float(np.mean(sorted_vals[:k_actual]))

    if primary == "max":
        score_primary = score_max
    elif primary == "mean_top_1pct":
        score_primary = score_top_pct
    elif primary == "mean_top_k":
        score_primary = score_top_k
    else:
        raise ValueError(f"Unknown pooling primary mode: {primary}")

    return {
        "status": "inspectable",
        "score_primary": score_primary,
        "score_max": score_max,
        "score_top_pct": score_top_pct,
        "score_top_k": score_top_k,
        "valid_pixel_count": n_valid,
        "mask_coverage": mask_coverage,
    }


def extract_candidates(
    anomaly_map: np.ndarray,
    inspectable_mask: np.ndarray,
    threshold: float,
    min_area: int = 15,
    max_area: int = 15000,
    morph_open: int = 0,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Connected components extraction of anomaly candidate regions.
    Coordinates bbox [x1, y1, x2, y2] in canonical coordinate frame.
    Supports min_area ablation (min_area=15 baseline vs min_area=1 ablation).
    """
    binary = np.where((anomaly_map >= threshold) & (inspectable_mask > 0), 255, 0).astype(np.uint8)

    if morph_open > 0:
        k = morph_open if morph_open % 2 == 1 else morph_open + 1
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    candidates: List[Dict[str, Any]] = []
    # stats indices: cv2.CC_STAT_LEFT, TOP, WIDTH, HEIGHT, AREA
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue

        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        w = int(stats[label, cv2.CC_STAT_WIDTH])
        h = int(stats[label, cv2.CC_STAT_HEIGHT])

        component_mask = labels[y : y + h, x : x + w] == label
        comp_scores = anomaly_map[y : y + h, x : x + w][component_mask]

        peak_score = float(np.max(comp_scores)) if comp_scores.size else 0.0
        mean_score = float(np.mean(comp_scores)) if comp_scores.size else 0.0

        candidates.append({
            "bbox": [x, y, x + w, y + h],
            "area": area,
            "peak_score": peak_score,
            "mean_score": mean_score,
            "centroid": [float(centroids[label][0]), float(centroids[label][1])],
            "threshold": threshold,
        })

    candidates.sort(key=lambda c: c["peak_score"], reverse=True)
    return candidates, binary
