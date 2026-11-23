"""
Training, reload verification, calibration, and test scoring entrypoints for
Reverse Distillation (`src.models.reverse_distillation.fit`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from src.benchmark.calibration import calibrate_model_on_val_normal
from src.benchmark.data import (
    find_project_dir,
    get_model_artifact_dir,
    get_phase2_run_dir,
    load_benchmark_config,
    load_phase2_config,
    load_phase2_dataset_bundle,
    load_train_normal_samples,
)
from src.benchmark.scoring import score_test_dataset
from src.models.reverse_distillation.adapter import MaskAwareReverseDistillation
from src.phase2.provenance import compute_sha256_file


def fit_reverse_distillation(
    project_dir: Optional[Path] = None,
    config_relpath: str = "configs/frame_anomaly_models.yaml",
    study_id: Optional[str] = None,
    model_run_id: Optional[str] = None,
    device_override: Optional[str] = None,
    epochs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Fits `MaskAwareReverseDistillation` strictly on confirmed `train_normal` ROI samples,
    saves `checkpoint/reverse_distillation_weights.pt` and `checkpoint/checkpoint_meta.json`,
    and performs a reload consistency smoke test.
    """
    project = find_project_dir(project_dir)
    cfg_bench = load_benchmark_config(project, config_relpath)
    cfg2 = load_phase2_config(project, cfg_bench)

    sid = str(study_id or cfg_bench.get("study_id", "pilot_phase2_run_02"))
    m_cfg = dict(cfg_bench["models"]["reverse_distillation"])
    m_run_id = str(model_run_id or m_cfg.get("model_run_id", "reverse_distillation_run_01"))
    device = str(device_override or m_cfg.get("device", "cuda"))
    img_size = tuple(m_cfg.get("img_size", [512, 256]))
    epochs = int(epochs_override or m_cfg.get("epochs", 30))

    run_dir = get_phase2_run_dir(project, cfg_bench)
    train_bundle = load_train_normal_samples(run_dir, expected_img_size=img_size, cfg2=cfg2)
    provenance_hashes = train_bundle["provenance_hashes"]

    artifact_dir = get_model_artifact_dir(
        project, cfg_bench, "reverse_distillation", study_id=sid, model_run_id=m_run_id
    )
    ckpt_dir = artifact_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "reverse_distillation_weights.pt"

    print("==================================================")
    print("Fit Reverse Distillation Frame Anomaly Detector")
    print(f"Study ID / Model Run: {sid} / {m_run_id}")
    print(f"Training Normal ROIs: {len(train_bundle['records'])} across {len(train_bundle['video_ids'])} videos")
    print(f"Epochs:               {epochs} | Device: {device}")
    print("==================================================")

    detector = MaskAwareReverseDistillation(
        backbone=str(m_cfg.get("backbone", "resnet18")),
        layers=tuple(m_cfg.get("layers", ["layer1", "layer2", "layer3"])),
        img_size=img_size,
        bottleneck_channels=int(m_cfg.get("bottleneck_channels", 256)),
        epochs=epochs,
        batch_size=int(m_cfg.get("batch_size", 8)),
        learning_rate=float(m_cfg.get("learning_rate", 0.002)),
        weight_decay=float(m_cfg.get("weight_decay", 1e-5)),
        internal_monitor_video_count=int(m_cfg.get("internal_monitor_video_count", 2)),
        gaussian_sigma=float(m_cfg.get("gaussian_sigma", 2.0)),
        min_patch_valid_ratio=float(m_cfg.get("min_patch_valid_ratio", 0.5)),
        min_patch_support_ratio=float(m_cfg.get("min_patch_support_ratio", 0.5)),
        fill_rule=str(m_cfg.get("fill_rule", "zero")),
        random_seed=int(m_cfg.get("random_seed", 1024)),
        device=device,
    )

    fit_meta = {
        "study_id": sid,
        "model_run_id": m_run_id,
        "fit_device": str(detector.device),
        "train_video_ids": train_bundle["video_ids"],
        "train_group_ids": train_bundle["group_ids"],
        **provenance_hashes,
    }
    meta = detector.fit(train_bundle=train_bundle, metadata=fit_meta)
    ckpt_sha = detector.save(ckpt_path)

    # Reload consistency smoke test
    sample_img = train_bundle["images_bgr"][0]
    sample_msk = train_bundle["masks"][0]
    out1 = detector.predict(sample_img, sample_msk)

    reloaded = MaskAwareReverseDistillation(device=str(detector.device), img_size=img_size)
    reloaded.load(ckpt_path, expected_hashes=provenance_hashes, expected_img_size=img_size)
    out2 = reloaded.predict(sample_img, sample_msk)

    max_diff = float(np.max(np.abs(out1["anomaly_map"] - out2["anomaly_map"])))
    if max_diff >= 1e-4:
        raise RuntimeError(f"Reverse Distillation reload smoke test failed: max_diff={max_diff}")

    print(f"Best epoch:           {meta['best_epoch']} (monitor_loss={meta['best_internal_monitor_loss']:.5f})")
    print(f"Border hotspot diag:  {meta['border_hotspot_diagnostic']}")
    print(f"Saved checkpoint:     {ckpt_path} (max reload diff={max_diff:.2e})")

    return {
        "detector": reloaded,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": ckpt_sha,
        "metadata": meta,
        "artifact_dir": artifact_dir,
    }


def calibrate_reverse_distillation(
    project_dir: Optional[Path] = None,
    config_relpath: str = "configs/frame_anomaly_models.yaml",
    study_id: Optional[str] = None,
    model_run_id: Optional[str] = None,
    device_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Loads the fitted Reverse Distillation checkpoint and calibrates the decision
    threshold strictly on confirmed `val_calibration` normal frames.
    """
    project = find_project_dir(project_dir)
    cfg_bench = load_benchmark_config(project, config_relpath)
    cfg2 = load_phase2_config(project, cfg_bench)

    sid = str(study_id or cfg_bench.get("study_id", "pilot_phase2_run_02"))
    m_cfg = dict(cfg_bench["models"]["reverse_distillation"])
    m_run_id = str(model_run_id or m_cfg.get("model_run_id", "reverse_distillation_run_01"))
    device = str(device_override or m_cfg.get("device", "cuda"))
    img_size = tuple(m_cfg.get("img_size", [512, 256]))

    run_dir = get_phase2_run_dir(project, cfg_bench)
    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    provenance_hashes = bundle["provenance_hashes"]

    artifact_dir = get_model_artifact_dir(
        project, cfg_bench, "reverse_distillation", study_id=sid, model_run_id=m_run_id
    )
    ckpt_path = artifact_dir / "checkpoint" / "reverse_distillation_weights.pt"
    cal_path = artifact_dir / "calibration.json"

    detector = MaskAwareReverseDistillation(device=device, img_size=img_size)
    detector.load(ckpt_path, expected_hashes=provenance_hashes, expected_img_size=img_size)
    ckpt_sha = compute_sha256_file(ckpt_path)

    cal_cfg = cfg_bench.get("calibration", {})
    cal_doc = calibrate_model_on_val_normal(
        detector=detector,
        model_name="Reverse_Distillation",
        model_run_id=m_run_id,
        study_id=sid,
        run_dir=run_dir,
        checkpoint_sha256=ckpt_sha,
        output_calibration_path=cal_path,
        frame_quantile=float(cal_cfg.get("frame_quantile", 0.99)),
        primary_pooling=str(cal_cfg.get("primary_pooling", "max")),
        top_k=int(cal_cfg.get("top_k", 50)),
        top_pct=float(cal_cfg.get("top_pct", 0.01)),
        expected_img_size=img_size,
        cfg2=cfg2,
    )
    print(
        f"[Reverse_Distillation] Calibrated threshold on {cal_doc['inspectable_frames']} val_calibration "
        f"normal frames ({cal_doc['calibration_videos_count']} videos): threshold={cal_doc['frame_threshold']:.6f}"
    )
    return cal_doc


def score_reverse_distillation(
    project_dir: Optional[Path] = None,
    config_relpath: str = "configs/frame_anomaly_models.yaml",
    study_id: Optional[str] = None,
    model_run_id: Optional[str] = None,
    device_override: Optional[str] = None,
    max_frames: Optional[int] = None,
    use_roi_cache: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Loads the fitted Reverse Distillation checkpoint and locked calibration threshold,
    then scores all test frames and writes the contract artifacts.
    """
    project = find_project_dir(project_dir)
    cfg_bench = load_benchmark_config(project, config_relpath)
    cfg2 = load_phase2_config(project, cfg_bench)

    sid = str(study_id or cfg_bench.get("study_id", "pilot_phase2_run_02"))
    study_status = str(cfg_bench.get("study_status", "pilot"))
    m_cfg = dict(cfg_bench["models"]["reverse_distillation"])
    m_run_id = str(model_run_id or m_cfg.get("model_run_id", "reverse_distillation_run_01"))
    device = str(device_override or m_cfg.get("device", "cuda"))
    img_size = tuple(m_cfg.get("img_size", [512, 256]))

    run_dir = get_phase2_run_dir(project, cfg_bench)
    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    provenance_hashes = bundle["provenance_hashes"]

    artifact_dir = get_model_artifact_dir(
        project, cfg_bench, "reverse_distillation", study_id=sid, model_run_id=m_run_id
    )
    ckpt_path = artifact_dir / "checkpoint" / "reverse_distillation_weights.pt"
    cal_path = artifact_dir / "calibration.json"
    if not cal_path.is_file():
        raise FileNotFoundError(f"Reverse Distillation calibration.json not found: {cal_path}; run calibrate first.")

    detector = MaskAwareReverseDistillation(device=device, img_size=img_size)
    detector.load(ckpt_path, expected_hashes=provenance_hashes, expected_img_size=img_size)
    ckpt_sha = compute_sha256_file(ckpt_path)
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    if calibration.get("checkpoint_sha256") != ckpt_sha:
        raise ValueError(
            "Reverse Distillation calibration.json does not match current checkpoint SHA-256; re-run calibrate."
        )

    return score_test_dataset(
        detector=detector,
        model_name="Reverse_Distillation",
        model_run_id=m_run_id,
        study_id=sid,
        study_status=study_status,
        project_dir=project,
        run_dir=run_dir,
        cfg_bench=cfg_bench,
        cfg2=cfg2,
        model_config=m_cfg,
        calibration=calibration,
        calibration_path=cal_path,
        checkpoint_sha256=ckpt_sha,
        artifact_dir=artifact_dir,
        max_frames=max_frames,
        use_roi_cache=use_roi_cache,
        verbose=verbose,
    )
