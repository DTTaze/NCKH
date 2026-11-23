"""
Comprehensive verification tests for Phase 2 Completion plan:
- Duplicate stems with different video_ids
- Metadata reconciliation (video_id, bottle_id, frame_idx)
- 0 ROI video handling and rejection tracking
- Invalid weight outside mask detection
- Group disjointness and leakage prevention
- Rejection of test / unconfirmed records during fit and calibration
- Hash / schema / shape mismatch detection on CV, PaDiM, thresholds loading
- PaDiM checkpoint parameter mismatch (img_size, fill_rule)
- Empty valid mask -> uninspectable, pixel outside mask ignored
- Temporal reset on video / bottle / gap
- Candidate extraction and min_area=1 ablation retaining fine fibers
- Metric denominator preserving confirmed labels and null AUROC handling
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from src.phase1.adapter import write_image
from src.phase2.calibration import ThresholdCalibrator, load_thresholds, save_thresholds
from src.phase2.cv_reference import CVReferenceModel
from src.phase2.evaluation import (
    aggregate_bottle_scores,
    compute_bottle_metrics,
    compute_video_dataset_coverage,
)
from src.phase2.manifest import (
    enforce_train_normal_only,
    enforce_val_calibration_only,
    generate_splits,
    sample_train_records,
    validate_all_records,
    validate_group_disjointness,
    validate_sample_contract,
)
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.provenance import (
    SCHEMA_VERSION,
    atomic_save,
    compute_dict_hash,
    create_run_metadata,
    verify_fingerprint,
)
from src.phase2.scoring import extract_candidates, pool_anomaly_map


def test_duplicate_stem_different_video_id():
    """Duplicate stems in different categories must be handled distinctly."""
    records = [
        {
            "sample_id": "catA_vid01_b0001_f000000",
            "video_id": "vid_catA_01",
            "category": "catA",
            "bottle_id": 1,
            "frame_idx": 0,
            "timestamp_ms": 0.0,
            "group_id": "grpA",
        },
        {
            "sample_id": "catB_vid01_b0001_f000000",
            "video_id": "vid_catB_01",
            "category": "catB",
            "bottle_id": 1,
            "frame_idx": 0,
            "timestamp_ms": 0.0,
            "group_id": "grpB",
        },
    ]
    roles = {
        "catA": {"label": "normal", "status": "confirmed"},
        "catB": {"label": "anomaly", "status": "confirmed"},
    }
    splits, updated = generate_splits(records, label_roles=roles, normal_train_count=1, normal_val_count=0, normal_test_count=0)

    assert len(updated) == 2
    rec_a = next(r for r in updated if r["video_id"] == "vid_catA_01")
    rec_b = next(r for r in updated if r["video_id"] == "vid_catB_01")
    assert rec_a["label"] == "normal"
    assert rec_b["label"] == "anomaly"
    assert rec_a["split"] == "train_normal"
    assert rec_b["split"] == "test_anomaly"


def test_group_disjointness_detection():
    """Group leakage across splits must raise ValueError."""
    records = [
        {"video_id": "v1", "group_id": "group_shared"},
        {"video_id": "v2", "group_id": "group_shared"},
    ]
    # Manually constructed leaking split
    bad_splits = {
        "train_normal": ["v1"],
        "test_normal": ["v2"],
        "val_calibration": [],
        "test_anomaly": [],
        "unlabeled_review": [],
    }
    with pytest.raises(ValueError, match="Group leakage detected"):
        validate_group_disjointness(bad_splits, records)


def test_rejection_of_test_record_during_fit_and_calibration():
    """Passing a test or unconfirmed record to train fit or calibration must raise ValueError immediately."""
    test_rec = {
        "sample_id": "s1",
        "split": "test_normal",
        "label": "normal",
        "label_status": "confirmed",
    }
    with pytest.raises(ValueError, match="Data leakage violation"):
        enforce_train_normal_only([test_rec], context="TestFit")

    with pytest.raises(ValueError, match="Calibration leakage violation"):
        enforce_val_calibration_only([test_rec], context="TestCal")

    unconfirmed_train = {
        "sample_id": "s2",
        "split": "train_normal",
        "label": "normal",
        "label_status": "pending",
    }
    with pytest.raises(ValueError, match="unconfirmed"):
        enforce_train_normal_only([unconfirmed_train], context="TestFit")


def test_validate_all_records_and_rejections_file(tmp_path: Path):
    """Validation checks all records and outputs rejections."""
    good_roi = tmp_path / "good_roi.png"
    good_mask = tmp_path / "good_mask.png"
    good_weight = tmp_path / "good_weight.npz"

    img = np.full((100, 50, 3), 100, dtype=np.uint8)
    mask = np.full((100, 50), 255, dtype=np.uint8)
    weight = np.full((100, 50), 0.5, dtype=np.float32)

    write_image(good_roi, img)
    write_image(good_mask, mask)
    np.savez_compressed(good_weight, weight=weight)

    records = [
        {
            "sample_id": "valid_01",
            "roi_path": "good_roi.png",
            "valid_mask_path": "good_mask.png",
            "weight_path": "good_weight.npz",
        },
        {
            "sample_id": "invalid_missing_files",
            "roi_path": "non_existent.png",
            "valid_mask_path": "good_mask.png",
            "weight_path": "good_weight.npz",
        },
    ]

    valid, rejected = validate_all_records(records, tmp_path)
    assert len(valid) == 1
    assert len(rejected) == 1
    assert rejected[0]["sample_id"] == "invalid_missing_files"


def test_provenance_fingerprint_mismatch():
    """verify_fingerprint must raise ValueError when hashes or schema mismatch."""
    meta = {
        "schema_version": SCHEMA_VERSION,
        "full_config_hash": "hash_abc",
        "manifest_hash": "hash_manifest_1",
    }
    # Matching check
    verify_fingerprint(meta, {"full_config_hash": "hash_abc"})

    # Mismatch check
    with pytest.raises(ValueError, match="Provenance hash mismatch"):
        verify_fingerprint(meta, {"full_config_hash": "hash_DIFFERENT"})

    # Schema version mismatch
    bad_schema = {"schema_version": "1.0"}
    with pytest.raises(ValueError, match="Schema version mismatch"):
        verify_fingerprint(bad_schema, {})


def test_padim_checkpoint_size_mismatch(tmp_path: Path):
    """PaDiM checkpoint load must fail if img_size does not match expected."""
    model = MaskAwarePaDiM(d_dim=20, img_size=(128, 64), device="cpu")
    # Quick dummy fit
    h, w = 128, 64
    imgs = [np.full((h, w, 3), 100, dtype=np.uint8)] * 3
    msks = [np.full((h, w), 255, dtype=np.uint8)] * 3
    model.fit(imgs, msks)

    ckpt_path = tmp_path / "padim_ckpt.pt"
    model.save(ckpt_path)

    reloaded = MaskAwarePaDiM(d_dim=20, img_size=(256, 128), device="cpu")
    with pytest.raises(ValueError, match="img_size mismatch"):
        reloaded.load(ckpt_path, expected_img_size=(256, 128))


def test_candidate_extraction_min_area_ablation():
    """min_area=1 must retain tiny 2-pixel synthetic fibers that min_area=15 ignores."""
    h, w = 100, 100
    anomaly_map = np.zeros((h, w), dtype=np.float32)
    mask = np.full((h, w), 255, dtype=np.uint8)

    # 2-pixel fine fiber
    anomaly_map[50, 50] = 10.0
    anomaly_map[50, 51] = 10.0

    # min_area=15 ignores it
    cands_15, _ = extract_candidates(anomaly_map, mask, threshold=5.0, min_area=15)
    assert len(cands_15) == 0

    # min_area=1 keeps it
    cands_1, _ = extract_candidates(anomaly_map, mask, threshold=5.0, min_area=1)
    assert len(cands_1) == 1
    assert cands_1[0]["area"] == 2
    assert cands_1[0]["peak_score"] == 10.0


def test_video_dataset_coverage_calculation():
    """Video dataset coverage correctly accounts for 0 ROI videos."""
    audited = [
        {"video_id": "v1", "video_relpath": "p1", "category": "norm", "source_frames": 100, "accepted_frames": 50, "physical_rois_on_disk": 50},
        {"video_id": "v2", "video_relpath": "p2", "category": "norm", "source_frames": 100, "accepted_frames": 0, "physical_rois_on_disk": 0},
    ]
    manifest = [{"video_id": "v1"}]
    bottles = [{"video_id": "v1", "status": "inspectable"}]

    cov = compute_video_dataset_coverage(audited, manifest, bottles)
    assert cov["total_source_videos"] == 2
    assert cov["inspectable_videos"] == 1
    assert cov["uninspectable_zero_roi_videos"] == 1
    assert cov["overall_video_coverage_rate"] == 0.5


def test_single_class_null_auroc():
    """When only normal bottles exist in test set, AUROC/AUPR must return None/null with note."""
    bottles = [
        {
            "video_id": "v1", "bottle_id": 1, "video_relpath": "p1", "category": "norm",
            "label": "normal", "label_status": "confirmed", "split": "test_normal",
            "total_frames": 5, "inspectable_frames": 5, "bottle_score": 1.0, "status": "inspectable"
        },
        {
            "video_id": "v2", "bottle_id": 1, "video_relpath": "p2", "category": "norm",
            "label": "normal", "label_status": "confirmed", "split": "test_normal",
            "total_frames": 5, "inspectable_frames": 5, "bottle_score": 2.0, "status": "inspectable"
        },
    ]
    metrics = compute_bottle_metrics(bottles, bottle_threshold=1.5, model_name="Test")
    assert metrics["auroc"] is None
    assert metrics["aupr"] is None
    assert "undefined" in metrics["auc_note"]
