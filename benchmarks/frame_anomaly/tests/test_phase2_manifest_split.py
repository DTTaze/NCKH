"""
Tests for manifest contract validation and group-disjoint splitting.
"""

from pathlib import Path
import numpy as np
import pytest

from src.phase1.adapter import write_image
from src.phase2.manifest import (
    generate_splits,
    sample_train_records,
    validate_sample_contract,
)


def test_manifest_contract_validation(tmp_path: Path):
    roi_path = tmp_path / "roi.png"
    mask_path = tmp_path / "mask.png"
    weight_path = tmp_path / "weight.npz"

    img = np.full((512, 256, 3), 120, dtype=np.uint8)
    mask = np.zeros((512, 256), dtype=np.uint8)
    mask[100:400, 50:200] = 255
    weight = np.zeros((512, 256), dtype=np.float32)
    weight[mask > 0] = 0.8

    write_image(roi_path, img)
    write_image(mask_path, mask)
    np.savez_compressed(weight_path, weight=weight)

    record = {
        "sample_id": "test_sample_01",
        "roi_path": "roi.png",
        "valid_mask_path": "mask.png",
        "weight_path": "weight.npz",
    }

    ok, errors = validate_sample_contract(record, tmp_path)
    assert ok, f"Expected contract to pass, got errors: {errors}"

    # Test failure: non-zero weight outside mask
    bad_weight = weight.copy()
    bad_weight[0, 0] = 0.5  # outside mask
    np.savez_compressed(weight_path, weight=bad_weight)

    ok_bad, errors_bad = validate_sample_contract(record, tmp_path)
    assert not ok_bad
    assert any("Weight outside valid mask is non-zero" in err for err in errors_bad)


def test_splits_group_disjoint():
    records = []
    # 20 normal videos
    for i in range(20):
        vid_id = f"norm_vid_{i:02d}"
        for f in range(10):
            records.append({
                "sample_id": f"{vid_id}_b01_f{f:04d}",
                "video_id": vid_id,
                "category": "bình thường",
                "bottle_id": 1,
                "frame_idx": f,
                "timestamp_ms": float(f * 100),
            })
    # 5 abnormal confirmed videos
    for i in range(5):
        vid_id = f"anom_vid_{i:02d}"
        for f in range(10):
            records.append({
                "sample_id": f"{vid_id}_b01_f{f:04d}",
                "video_id": vid_id,
                "category": "nhỏ đỏ",
                "bottle_id": 1,
                "frame_idx": f,
                "timestamp_ms": float(f * 100),
            })

    label_roles = {
        "bình thường": {"label": "normal", "status": "confirmed"},
        "nhỏ đỏ": {"label": "anomaly", "status": "confirmed"},
    }

    splits, updated = generate_splits(
        records,
        seed=42,
        normal_train_count=12,
        normal_val_count=4,
        normal_test_count=4,
        label_roles=label_roles,
    )

    # Check disjointness
    train_vids = set(splits["train_normal"])
    val_vids = set(splits["val_calibration"])
    test_norm_vids = set(splits["test_normal"])
    test_anom_vids = set(splits["test_anomaly"])

    assert len(train_vids) == 12
    assert len(val_vids) == 4
    assert len(test_norm_vids) == 4
    assert len(test_anom_vids) == 5

    assert train_vids.isdisjoint(val_vids)
    assert train_vids.isdisjoint(test_norm_vids)
    assert val_vids.isdisjoint(test_norm_vids)
    assert test_anom_vids.isdisjoint(train_vids)


def test_train_sampling():
    records = []
    for f in range(50):
        records.append({
            "sample_id": f"vid01_b1_f{f}",
            "video_id": "vid01",
            "bottle_id": 1,
            "split": "train_normal",
            "timestamp_ms": float(f * 33.3),  # 30 fps (~33.3 ms per frame)
            "frame_idx": f,
        })

    sampled_ids = sample_train_records(records, min_time_delta_ms=100.0, max_frames_per_video=10)
    assert len(sampled_ids) == 10
    # Every frame should be at least ~100ms apart (at 33.3ms, every 3 or 4 frames)
    assert "vid01_b1_f0" in sampled_ids
    assert "vid01_b1_f1" not in sampled_ids
