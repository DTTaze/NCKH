"""
Tests for CVReferenceModel fit, residual computation, temporal cue, and reload.
"""

from pathlib import Path
import numpy as np
import pytest

from src.phase2.cv_reference import CVReferenceModel


def test_cv_reference_fit_and_residual(tmp_path: Path):
    h, w = 64, 32
    n_samples = 10

    images = []
    masks = []
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[10:54, 5:27] = 255

    for _ in range(n_samples):
        # Baseline normal image around intensity 100 with small noise
        noise = np.random.normal(0, 3, (h, w, 3))
        img = np.clip(100 + noise, 0, 255).astype(np.uint8)
        img[mask == 0] = 0
        images.append(img)
        masks.append(mask)

    model = CVReferenceModel(noise_floor=2.0, min_support_count=3)
    meta = model.fit(images, masks)

    assert meta["num_samples"] == n_samples
    assert model.median_intensity is not None
    assert np.all(model.sigma_intensity >= 2.0)

    # Save and reload test
    save_path = tmp_path / "cv_ref.npz"
    model.save(save_path)

    loaded_model = CVReferenceModel()
    loaded_model.load(save_path)
    assert np.array_equal(model.median_intensity, loaded_model.median_intensity)

    # Test prediction on normal-like sample -> low residual
    normal_test = np.full((h, w, 3), 100, dtype=np.uint8)
    normal_test[mask == 0] = 0
    pred_norm = loaded_model.predict(normal_test, mask)
    assert np.max(pred_norm["anomaly_map"]) < 3.0

    # Test prediction with defect (bright spot in liquid) -> high residual
    defect_test = normal_test.copy()
    defect_test[30:35, 15:20] = 250  # bright anomaly
    pred_def = loaded_model.predict(defect_test, mask)
    assert np.max(pred_def["anomaly_map"]) > 10.0


def test_cv_temporal_reset():
    h, w = 32, 32
    mask = np.full((h, w), 255, dtype=np.uint8)
    img1 = np.full((h, w, 3), 100, dtype=np.uint8)
    img2 = np.full((h, w, 3), 150, dtype=np.uint8)

    model = CVReferenceModel(temporal_max_dt_ms=100.0)
    model.median_intensity = np.full((h, w), 100.0, dtype=np.float32)
    model.sigma_intensity = np.full((h, w), 2.0, dtype=np.float32)
    model.median_gradient = np.zeros((h, w), dtype=np.float32)
    model.sigma_gradient = np.full((h, w), 2.0, dtype=np.float32)
    model.median_dog = np.zeros((h, w), dtype=np.float32)
    model.sigma_dog = np.full((h, w), 2.0, dtype=np.float32)
    model.support_mask = mask

    # Frame 1
    p1 = model.predict(img1, mask, video_id="v1", bottle_id=1, timestamp_ms=0.0)
    assert not p1["temporal_valid"]

    # Frame 2: same video and bottle within dt -> temporal valid
    p2 = model.predict(img2, mask, video_id="v1", bottle_id=1, timestamp_ms=50.0)
    assert p2["temporal_valid"]

    # Frame 3: different video -> temporal resets
    p3 = model.predict(img2, mask, video_id="v2", bottle_id=1, timestamp_ms=60.0)
    assert not p3["temporal_valid"]
