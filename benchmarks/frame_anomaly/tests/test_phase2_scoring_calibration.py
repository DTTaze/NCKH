"""
Tests for score pooling, uninspectable handling, candidate extraction, and calibration.
"""

import numpy as np
import pytest

from src.phase2.calibration import ThresholdCalibrator
from src.phase2.scoring import extract_candidates, pool_anomaly_map


def test_pool_empty_mask_uninspectable():
    anomaly_map = np.full((100, 100), 10.0, dtype=np.float32)
    empty_mask = np.zeros((100, 100), dtype=np.uint8)

    res = pool_anomaly_map(anomaly_map, empty_mask, primary="max")
    assert res["status"] == "uninspectable"
    assert res["score_primary"] is None
    assert res["score_max"] is None


def test_pool_outside_mask_ignored():
    anomaly_map = np.zeros((100, 100), dtype=np.float32)
    mask = np.zeros((100, 100), dtype=np.uint8)

    # Valid region has values around 5.0
    anomaly_map[40:60, 40:60] = 5.0
    mask[40:60, 40:60] = 255

    # Outside valid region has extreme artifact 999.0
    anomaly_map[0:10, 0:10] = 999.0

    res = pool_anomaly_map(anomaly_map, mask, primary="max")
    assert res["status"] == "inspectable"
    assert res["score_max"] == 5.0
    assert res["score_primary"] == 5.0


def test_extract_candidates():
    anomaly_map = np.zeros((100, 100), dtype=np.float32)
    mask = np.full((100, 100), 255, dtype=np.uint8)

    # Create defect blob
    anomaly_map[30:40, 30:40] = 8.0  # area 100

    candidates, binary = extract_candidates(anomaly_map, mask, threshold=4.0, min_area=20)
    assert len(candidates) == 1
    assert candidates[0]["area"] == 100
    assert candidates[0]["peak_score"] == 8.0
    assert candidates[0]["bbox"] == [30, 30, 40, 40]


def test_threshold_calibrator():
    calibrator = ThresholdCalibrator(frame_quantile=0.90, bottle_aggregation="max")

    # 100 frames from 2 bottles
    records = []
    for f in range(50):
        records.append({
            "video_id": "v1",
            "bottle_id": 1,
            "status": "inspectable",
            "score_primary": float(f),
        })
    for f in range(50):
        records.append({
            "video_id": "v2",
            "bottle_id": 1,
            "status": "inspectable",
            "score_primary": float(f * 0.5),
        })

    prov = calibrator.calibrate(records, model_name="TestModel")
    assert prov["inspectable_frames"] == 100
    assert prov["calibration_bottles_count"] == 2
    assert prov["frame_threshold"] > 0
    assert prov["bottle_threshold"] >= prov["frame_threshold"]
