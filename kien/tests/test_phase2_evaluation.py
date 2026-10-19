"""
Tests for bottle aggregation, classification metrics, and comparison table.
"""

import pytest

from src.phase2.evaluation import (
    aggregate_bottle_scores,
    compute_bottle_metrics,
    create_comparison_dataframe,
)


def test_bottle_metrics():
    # 4 normal bottles, 4 anomaly bottles
    bottles = []
    # Normal bottles: scores 1.0, 2.0, 3.0, 4.0
    for i, s in enumerate([1.0, 2.0, 3.0, 4.0]):
        bottles.append({
            "video_id": f"v_norm_{i}",
            "bottle_id": 1,
            "video_relpath": f"bình thường/v{i}.MOV",
            "category": "bình thường",
            "label": "normal",
            "label_status": "confirmed",
            "split": "test_normal",
            "total_frames": 10,
            "inspectable_frames": 10,
            "bottle_score": s,
            "status": "inspectable",
        })
    # Anomaly bottles: scores 4.5, 6.0, 7.0, 8.0
    for i, s in enumerate([4.5, 6.0, 7.0, 8.0]):
        bottles.append({
            "video_id": f"v_anom_{i}",
            "bottle_id": 1,
            "video_relpath": f"nhỏ đỏ/v{i}.MOV",
            "category": "nhỏ đỏ",
            "label": "anomaly",
            "label_status": "confirmed",
            "split": "test_anomaly",
            "total_frames": 10,
            "inspectable_frames": 10,
            "bottle_score": s,
            "status": "inspectable",
        })

    # Threshold set at 4.2
    metrics = compute_bottle_metrics(bottles, bottle_threshold=4.2, model_name="TestBaseline")

    assert metrics["tp"] == 4
    assert metrics["fp"] == 0
    assert metrics["fn"] == 0
    assert metrics["tn"] == 4
    assert metrics["anomaly_recall"] == 1.0
    assert metrics["normal_false_reject_rate"] == 0.0
    assert metrics["auroc"] == 1.0

    df = create_comparison_dataframe([metrics])
    assert len(df) == 1
    assert df.loc[0, "Recall (Anomaly)"] == "100.0%"
    assert df.loc[0, "False Reject (Normal)"] == "0.0%"
