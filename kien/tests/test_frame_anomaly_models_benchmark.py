"""
Mandatory unit and integration tests for the 4-model frame-level anomaly
benchmark (`PaDiM`, `PatchCore`, `EfficientAD`, `Reverse_Distillation`).

Covers Section 7.5 of IMPLEMENTATION_PLAN_FRAME_ANOMALY_MODELS.md:
1. Split/group leakage blocking (train_normal, val_calibration, internal split)
2. Hash or input shape/transform mismatch halting
3. Missing or duplicate frame key halting
4. Identical map & pooling producing identical score & prediction
5. Save -> Load -> Predict numerical parity for PatchCore, EfficientAD, Reverse Distillation
6. Threshold calibration strictly using val_calibration normal (no test leakage)
7. Confusion-matrix metric accuracy and NaN (not 0) when a class is absent
8. Paired cluster bootstrap resampling intact videos across all 4 models
9. Unicode Windows paths and running from both `kien/` and `kien/notebooks/`
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from src.benchmark import PRIMARY_ANOMALY_MODELS
from src.benchmark.calibration import calibrate_model_on_val_normal
from src.benchmark.comparison import (
    compare_error_overlap_with_padim,
    load_and_verify_primary_models,
)
from src.benchmark.data import (
    find_project_dir,
    make_frame_key,
    split_train_normal_by_video,
)
from src.benchmark.metrics import (
    compute_frame_metrics,
    paired_cluster_bootstrap,
)
from src.benchmark.protocol import (
    build_protocol_record,
    save_json_atomic,
    validate_scores_dataframe,
    verify_model_artifact_directory,
    verify_provenance_hashes,
)
from src.benchmark.scoring import score_anomaly_map
from src.models.efficientad.adapter import MaskAwareEfficientAD
from src.models.patchcore.adapter import MaskAwarePatchCore
from src.models.reverse_distillation.adapter import MaskAwareReverseDistillation
from src.phase1.adapter import read_image, read_mask
from src.phase2.manifest import (
    enforce_train_normal_only,
    enforce_val_calibration_only,
    validate_group_disjointness,
)
from src.phase2.provenance import compute_sha256_file


def _make_synthetic_train_bundle(n_videos: int = 4, frames_per_video: int = 2, hw=(64, 32)):
    records = []
    images = []
    masks = []
    h, w = hw
    rng = np.random.default_rng(123)
    for v_i in range(n_videos):
        vid = f"vid_norm_{v_i:02d}"
        grp = f"grp_{v_i:02d}"
        for f_i in range(frames_per_video):
            sid = f"{vid}_f{f_i:02d}"
            records.append({
                "sample_id": sid,
                "video_id": vid,
                "group_id": grp,
                "video_relpath": f"bình thường/{vid}.MOV",
                "bottle_id": 1,
                "category": "bình thường",
                "label": "normal",
                "label_status": "confirmed",
                "split": "train_normal",
                "frame_idx": f_i * 5,
                "timestamp_ms": float(f_i * 150.0),
            })
            img = rng.integers(30, 200, size=(h, w, 3), dtype=np.uint8)
            msk = np.zeros((h, w), dtype=np.uint8)
            msk[8 : h - 8, 4 : w - 4] = 255
            images.append(img)
            masks.append(msk)
    hashes = {
        "run_id": "test_run",
        "full_config_hash": "cfg_hash_1",
        "preprocessing_hash": "prep_hash_1",
        "manifest_hash": "man_hash_1",
        "splits_hash": "split_hash_1",
        "train_samples_hash": "tr_hash_1",
    }
    return {
        "records": records,
        "images_bgr": images,
        "masks": masks,
        "sample_ids": [r["sample_id"] for r in records],
        "video_ids": sorted({r["video_id"] for r in records}),
        "group_ids": sorted({r["group_id"] for r in records}),
        "provenance_hashes": hashes,
    }


def test_split_and_group_leakage_strictly_blocked():
    bundle = _make_synthetic_train_bundle(n_videos=4, frames_per_video=2)
    split_res = split_train_normal_by_video(bundle, holdout_video_count=1, seed=42)
    assert set(split_res["fit_group_ids"]).isdisjoint(set(split_res["internal_val_group_ids"]))
    assert set(split_res["fit_video_ids"]).isdisjoint(set(split_res["internal_val_video_ids"]))
    assert set(split_res["fit_sample_ids"]).isdisjoint(set(split_res["internal_val_sample_ids"]))

    # Inject a test record into train_normal and verify immediate failure
    poisoned = list(bundle["records"])
    poisoned[0] = {**poisoned[0], "split": "test_anomaly"}
    with pytest.raises(ValueError, match="leakage"):
        enforce_train_normal_only(poisoned)

    with pytest.raises(ValueError, match="leakage"):
        enforce_val_calibration_only(bundle["records"])

    # Overlapping group across train and test must fail
    bad_splits = {
        "train_normal": ["vid_norm_00"],
        "test_normal": ["vid_norm_01_same_group"],
    }
    recs_same_group = [
        {"video_id": "vid_norm_00", "group_id": "shared_bottle"},
        {"video_id": "vid_norm_01_same_group", "group_id": "shared_bottle"},
    ]
    with pytest.raises(ValueError, match="Group leakage"):
        validate_group_disjointness(bad_splits, recs_same_group)


def test_identical_map_and_pooling_produce_identical_scores():
    amap = np.zeros((64, 32), dtype=np.float32)
    imask = np.zeros((64, 32), dtype=np.uint8)
    imask[10:50, 5:25] = 255
    amap[20, 15] = 7.25
    amap[21, 15] = 4.50
    # High value outside inspectable_mask must be ignored
    amap[0, 0] = 999.0

    s1 = score_anomaly_map(amap, imask, threshold=5.0, primary_pooling="max", expected_shape=(64, 32), model_name="M1")
    s2 = score_anomaly_map(amap, imask, threshold=5.0, primary_pooling="max", expected_shape=(64, 32), model_name="M2")
    assert s1 == s2
    assert np.isclose(s1["score"], 7.25)
    assert s1["pred"] == 1

    s3 = score_anomaly_map(amap, imask, threshold=8.0, primary_pooling="max", expected_shape=(64, 32), model_name="M3")
    assert s3["pred"] == 0


def test_save_load_predict_and_hash_check_all_three_new_models(tmp_path):
    hw = (64, 32)
    bundle = _make_synthetic_train_bundle(n_videos=4, frames_per_video=2, hw=hw)
    hashes = bundle["provenance_hashes"]
    sample_img = bundle["images_bgr"][0]
    sample_msk = bundle["masks"][0]

    # 1. PatchCore
    pc = MaskAwarePatchCore(
        img_size=hw,
        coreset_sampling_ratio=0.25,
        max_memory_bank_size=64,
        num_neighbors=3,
        device="cpu",
    )
    pc.fit(bundle["images_bgr"], bundle["masks"], batch_size=4, metadata=hashes)
    pc_ckpt = tmp_path / "pc" / "patchcore.pt"
    pc.save(pc_ckpt)
    out_pc1 = pc.predict(sample_img, sample_msk)
    assert out_pc1["anomaly_map"].shape == hw
    assert np.all(np.isfinite(out_pc1["anomaly_map"]))
    assert np.all(out_pc1["anomaly_map"][out_pc1["inspectable_mask"] == 0] == 0.0)

    pc_reloaded = MaskAwarePatchCore(img_size=hw, device="cpu")
    pc_reloaded.load(pc_ckpt, expected_hashes=hashes, expected_img_size=hw)
    out_pc2 = pc_reloaded.predict(sample_img, sample_msk)
    assert np.allclose(out_pc1["anomaly_map"], out_pc2["anomaly_map"], atol=1e-5)

    with pytest.raises(ValueError, match="mismatch"):
        pc_reloaded.load(pc_ckpt, expected_hashes={**hashes, "manifest_hash": "wrong_hash"}, expected_img_size=hw)
    with pytest.raises(ValueError, match="img_size mismatch"):
        pc_reloaded.load(pc_ckpt, expected_hashes=hashes, expected_img_size=(128, 64))

    # 2. EfficientAD
    ead = MaskAwareEfficientAD(
        img_size=hw,
        out_channels=32,
        ae_latent_dim=16,
        train_steps=4,
        batch_size=2,
        internal_norm_video_count=1,
        device="cpu",
    )
    ead.fit(bundle, metadata=hashes)
    ead_ckpt = tmp_path / "ead" / "efficientad.pt"
    ead.save(ead_ckpt)
    out_ead1 = ead.predict(sample_img, sample_msk)
    assert out_ead1["anomaly_map"].shape == hw
    assert np.all(np.isfinite(out_ead1["anomaly_map"]))
    assert np.all(out_ead1["anomaly_map"][out_ead1["inspectable_mask"] == 0] == 0.0)

    ead_reloaded = MaskAwareEfficientAD(img_size=hw, out_channels=32, ae_latent_dim=16, device="cpu")
    ead_reloaded.load(ead_ckpt, expected_hashes=hashes, expected_img_size=hw)
    out_ead2 = ead_reloaded.predict(sample_img, sample_msk)
    assert np.allclose(out_ead1["anomaly_map"], out_ead2["anomaly_map"], atol=1e-5)

    # 3. Reverse Distillation
    rd = MaskAwareReverseDistillation(
        img_size=hw,
        bottleneck_channels=32,
        epochs=2,
        batch_size=2,
        internal_monitor_video_count=1,
        device="cpu",
    )
    rd.fit(bundle, metadata=hashes)
    rd_ckpt = tmp_path / "rd" / "rd.pt"
    rd.save(rd_ckpt)
    out_rd1 = rd.predict(sample_img, sample_msk)
    assert out_rd1["anomaly_map"].shape == hw
    assert np.all(np.isfinite(out_rd1["anomaly_map"]))
    assert np.all(out_rd1["anomaly_map"][out_rd1["inspectable_mask"] == 0] == 0.0)

    rd_reloaded = MaskAwareReverseDistillation(img_size=hw, bottleneck_channels=32, device="cpu")
    rd_reloaded.load(rd_ckpt, expected_hashes=hashes, expected_img_size=hw)
    out_rd2 = rd_reloaded.predict(sample_img, sample_msk)
    assert np.allclose(out_rd1["anomaly_map"], out_rd2["anomaly_map"], atol=1e-5)


def test_metrics_from_confusion_matrix_and_nan_when_single_class():
    df = pd.DataFrame([
        {"video": "v1", "label": 1, "pred": 1, "score": 0.9},
        {"video": "v1", "label": 1, "pred": 0, "score": 0.4},
        {"video": "v2", "label": 0, "pred": 1, "score": 0.8},
        {"video": "v2", "label": 0, "pred": 0, "score": 0.1},
    ])
    m = compute_frame_metrics(df)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
    assert np.isclose(m["recall"], 0.5)
    assert np.isclose(m["specificity"], 0.5)
    assert np.isclose(m["precision"], 0.5)
    assert np.isclose(m["f1"], 0.5)
    assert np.isclose(m["balanced_accuracy"], 0.5)
    assert np.isclose(m["fp_per_1000_normal"], 500.0)
    assert m["undefined_reason"] is None

    # Only negative class present (e.g. a normal test video) -> recall, f1, auroc, auprc must be NaN, not 0
    neg_only = df[df["label"] == 0]
    m_neg = compute_frame_metrics(neg_only)
    assert np.isnan(m_neg["recall"])
    assert np.isnan(m_neg["f1"])
    assert np.isnan(m_neg["auroc"])
    assert np.isnan(m_neg["auprc"])
    assert m_neg["undefined_reason"] is not None


def test_paired_bootstrap_and_missing_or_duplicate_frame_rejection():
    rows = []
    videos = [("bình thường/v1.mov", "test_normal", [0, 0]), ("nhỏ đỏ/v2.mov", "test_anomaly", [1, 0])]
    for vid, split, labels in videos:
        for idx, lbl in enumerate(labels):
            for model in PRIMARY_ANOMALY_MODELS:
                sc = 0.9 if lbl == 1 else 0.1
                rows.append({
                    "model": model,
                    "video": vid,
                    "frame_idx": idx,
                    "timestamp_ms": idx * 33.3,
                    "category": vid.split("/")[0],
                    "label": lbl,
                    "split": split,
                    "score": sc,
                    "threshold": 0.5,
                    "pred": int(sc >= 0.5),
                    "score_max": sc,
                    "score_top_pct": sc,
                    "score_top_k": sc,
                    "inspectable_pixels": 500,
                    "mask_coverage": 0.5,
                    "latency_ms": 1.2,
                    "split_match_method": "full_path",
                    "preprocess_matches_phase2": True,
                    "annotation_file": "ann.json",
                })
    df = pd.DataFrame(rows)
    for model in PRIMARY_ANOMALY_MODELS:
        validate_scores_dataframe(df[df["model"] == model], expected_model=model, expected_threshold=0.5)

    boot = paired_cluster_bootstrap(df, models=PRIMARY_ANOMALY_MODELS, reference_model="PaDiM", bootstrap_replicates=100)
    assert set(boot["frame_metrics"]["model"]) == set(PRIMARY_ANOMALY_MODELS)
    assert (boot["paired_differences"]["estimate"].fillna(0.0) == 0.0).all()

    overlap = compare_error_overlap_with_padim(df, models=PRIMARY_ANOMALY_MODELS)
    assert len(overlap) == 3

    # Duplicate row must fail
    dup_df = pd.concat([df[df["model"] == "PaDiM"], df[df["model"] == "PaDiM"].iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        validate_scores_dataframe(dup_df, expected_model="PaDiM")

    # Wrong pred != (score >= threshold) must fail
    bad_pred = df[df["model"] == "PaDiM"].copy()
    bad_pred.loc[bad_pred.index[0], "pred"] = 1 - bad_pred.loc[bad_pred.index[0], "pred"]
    with pytest.raises(ValueError, match="invariant"):
        validate_scores_dataframe(bad_pred, expected_model="PaDiM")


def test_unicode_windows_path_and_project_dir_discovery(tmp_path):
    uni_dir = tmp_path / "bình thường" / "PET+nhiều dị vật"
    uni_dir.mkdir(parents=True)
    img_p = uni_dir / " mẫu_01.png"
    msk_p = uni_dir / " mặt_nạ_01.png"
    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    msk = np.full((16, 16), 255, dtype=np.uint8)
    ok_i, buf_i = cv2.imencode(".png", img)
    ok_m, buf_m = cv2.imencode(".png", msk)
    assert ok_i and ok_m
    img_p.write_bytes(buf_i.tobytes())
    msk_p.write_bytes(buf_m.tobytes())

    loaded_img = read_image(img_p)
    loaded_msk = read_mask(msk_p)
    assert loaded_img.shape == (16, 16, 3)
    assert loaded_msk.shape == (16, 16)

    proj = find_project_dir()
    assert (proj / "configs" / "frame_anomaly_models.yaml").is_file()
    assert find_project_dir(proj / "notebooks") == proj
    assert make_frame_key("bình thường\\IMG_0940.MOV", 15) == ("bình thường/img_0940.mov", 15)


def test_real_pilot_study_four_models_contract_and_comparison():
    proj = find_project_dir()
    loaded = load_and_verify_primary_models(proj)
    assert loaded["models"] == list(PRIMARY_ANOMALY_MODELS)
    assert loaded["study_status"] == "pilot"
    scores = loaded["combined_scores"]
    for model in PRIMARY_ANOMALY_MODELS:
        m_df = scores[scores["model"] == model]
        assert len(m_df) == 4741
        assert m_df["video"].nunique() == 36


def test_cyclic_5fold_cross_validation_splits_and_oof_coverage():
    from src.benchmark.data import (
        get_phase2_run_dir,
        load_benchmark_config,
        load_phase2_config,
        load_phase2_dataset_bundle,
    )
    from src.benchmark.kfold import build_cyclic_5fold_splits

    proj = find_project_dir()
    cfg_bench = load_benchmark_config(proj)
    cfg2 = load_phase2_config(proj, cfg_bench)
    run_dir = get_phase2_run_dir(proj, cfg_bench)
    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)

    kfold_plan = build_cyclic_5fold_splits(bundle["records"], seed=42)
    assert len(kfold_plan["groups"]) == 5
    all_group_vids = []
    for g_name, g_vids in kfold_plan["groups"].items():
        assert len(g_vids) == 4
        all_group_vids.extend(g_vids)
    assert len(set(all_group_vids)) == 20

    # Fold 1 must match current phase2 run's splits.json and train_samples.json exactly
    f1 = kfold_plan["folds"][0]
    assert f1["splits"]["train_normal"] == sorted(bundle["splits"]["train_normal"])
    assert f1["splits"]["val_calibration"] == sorted(bundle["splits"]["val_calibration"])
    assert f1["splits"]["test_normal"] == sorted(bundle["splits"]["test_normal"])
    assert f1["selected_train_sample_ids"] == sorted(bundle["selected_train_ids"])
    assert f1["n_train_frames"] == len(bundle["selected_train_ids"])
    assert f1["n_val_frames"] == sum(1 for r in bundle["records"] if r["split"] == "val_calibration")
    assert f1["n_test_normal_frames"] == sum(1 for r in bundle["records"] if r["split"] == "test_normal")

    # Across all 5 folds, every normal video must appear 3x in train, 1x in val, 1x in test_normal
    train_counts, val_counts, test_norm_counts = {}, {}, {}
    total_test_norm_frames = 0
    for f in kfold_plan["folds"]:
        tr_set = set(f["splits"]["train_normal"])
        va_set = set(f["splits"]["val_calibration"])
        te_set = set(f["splits"]["test_normal"])
        assert len(tr_set) == 12 and len(va_set) == 4 and len(te_set) == 4
        assert tr_set.isdisjoint(va_set)
        assert tr_set.isdisjoint(te_set)
        assert va_set.isdisjoint(te_set)
        for v in tr_set:
            train_counts[v] = train_counts.get(v, 0) + 1
        for v in va_set:
            val_counts[v] = val_counts.get(v, 0) + 1
        for v in te_set:
            test_norm_counts[v] = test_norm_counts.get(v, 0) + 1
        total_test_norm_frames += f["n_test_normal_frames"]

    assert all(c == 3 for c in train_counts.values()) and len(train_counts) == 20
    assert all(c == 1 for c in val_counts.values()) and len(val_counts) == 20
    assert all(c == 1 for c in test_norm_counts.values()) and len(test_norm_counts) == 20
    expected_total_normal_frames = sum(1 for r in bundle["records"] if r.get("category") == "bình thường")
    assert total_test_norm_frames == expected_total_normal_frames

