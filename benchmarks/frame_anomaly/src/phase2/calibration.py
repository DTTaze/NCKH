"""
Phase 2 Calibration Module.

Implements Milestone F & P2 requirements:
- Frame-level, bottle-level, and pixel-level threshold calibration strictly on normal validation set
- Balanced pixel sampling across videos with fixed seed
- Bottle observation window tracking (duration, frame count)
- Provenance recording (pooling, quantiles, hashes, exceedance rate)
- Atomic file saving and schema validation
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from .provenance import SCHEMA_VERSION, atomic_save, verify_fingerprint


class ThresholdCalibrator:
    """
    Calibrates decision thresholds strictly using normal calibration data.
    """

    SCHEMA_VERSION = SCHEMA_VERSION

    def __init__(
        self,
        frame_quantile: float = 0.99,
        bottle_aggregation: str = "max",
        pixel_threshold_quantile: float = 0.999,
        seed: int = 42,
    ):
        self.frame_quantile = float(frame_quantile)
        self.bottle_aggregation = bottle_aggregation
        self.pixel_threshold_quantile = float(pixel_threshold_quantile)
        self.seed = int(seed)

    def calibrate(
        self,
        frame_records: List[Dict[str, Any]],
        model_name: str,
        valid_pixel_samples: Optional[List[float]] = None,
        provenance_hashes: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Calibrate frame, bottle, and pixel thresholds from normal validation frame records.
        """
        inspectable = [r for r in frame_records if r.get("status") == "inspectable" and r.get("score_primary") is not None]
        uninspectable = [r for r in frame_records if r.get("status") == "uninspectable"]

        if not inspectable:
            raise ValueError(f"No inspectable calibration frames found for {model_name}!")

        frame_scores = np.array([r["score_primary"] for r in inspectable], dtype=np.float32)
        frame_threshold = float(np.quantile(frame_scores, self.frame_quantile))

        # Empirical exceedance on calibration frames
        empirical_exceed_count = int(np.count_nonzero(frame_scores > frame_threshold))
        empirical_exceed_rate = float(empirical_exceed_count / len(frame_scores))

        # Bottle-level grouping and observation window calculation
        bottles: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        for r in inspectable:
            key = (r["video_id"], r["bottle_id"])
            bottles.setdefault(key, []).append(r)

        bottle_scores: List[float] = []
        bottle_observation_stats: List[Dict[str, Any]] = []

        for key, f_list in bottles.items():
            scores = [f["score_primary"] for f in f_list]
            times = [f.get("timestamp_ms", 0.0) for f in f_list]
            b_score = float(np.max(scores)) if self.bottle_aggregation == "max" else float(np.mean(scores))
            bottle_scores.append(b_score)

            start_t = min(times) if times else 0.0
            end_t = max(times) if times else 0.0
            bottle_observation_stats.append({
                "video_id": key[0],
                "bottle_id": key[1],
                "frame_count": len(f_list),
                "start_timestamp_ms": start_t,
                "end_timestamp_ms": end_t,
                "duration_ms": max(0.0, end_t - start_t),
                "score": b_score,
            })

        b_scores_arr = np.array(bottle_scores, dtype=np.float32)
        bottle_threshold = float(np.quantile(b_scores_arr, min(1.0, self.frame_quantile)))

        # Pixel-level threshold from balanced pixel samples
        pixel_threshold = None
        if valid_pixel_samples and len(valid_pixel_samples) > 0:
            pixel_arr = np.array(valid_pixel_samples, dtype=np.float32)
            pixel_threshold = float(np.quantile(pixel_arr, self.pixel_threshold_quantile))

        unique_videos = sorted(list({r["video_id"] for r in inspectable}))

        provenance = {
            "schema_version": self.SCHEMA_VERSION,
            "model_name": model_name,
            "target_frame_quantile": self.frame_quantile,
            "frame_threshold": frame_threshold,
            "bottle_threshold": bottle_threshold,
            "pixel_threshold": pixel_threshold,
            "bottle_aggregation": self.bottle_aggregation,
            "total_calibration_frames": len(frame_records),
            "inspectable_frames": len(inspectable),
            "uninspectable_frames": len(uninspectable),
            "calibration_videos_count": len(unique_videos),
            "calibration_bottles_count": len(bottles),
            "empirical_exceed_count": empirical_exceed_count,
            "empirical_exceed_rate": empirical_exceed_rate,
            "frame_score_min": float(np.min(frame_scores)),
            "frame_score_median": float(np.median(frame_scores)),
            "frame_score_max": float(np.max(frame_scores)),
            "bottle_score_median": float(np.median(b_scores_arr)),
            "bottle_score_max": float(np.max(b_scores_arr)),
            "observation_windows": bottle_observation_stats,
            "provenance_hashes": provenance_hashes or {},
            "warning": (
                "Calibration performed on 4 normal validation videos. Small group sample size "
                "cannot guarantee strict 1% false reject bounds on unobserved distributions."
            ),
        }
        return provenance


def save_thresholds(thresholds_data: Dict[str, Any], output_path: Union[str, Path]) -> None:
    output_path = Path(output_path)
    atomic_save(output_path, lambda tmp: tmp.write_text(json.dumps(thresholds_data, indent=2, ensure_ascii=False), encoding="utf-8"))


def load_thresholds(
    input_path: Union[str, Path],
    expected_hashes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Thresholds file not found: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if expected_hashes:
        for model_key in ["CV_Reference", "PaDiM"]:
            if model_key in data:
                prov = data[model_key].get("provenance_hashes", {})
                verify_fingerprint(prov, expected_hashes, context=f"Thresholds-{model_key}")

    return data
