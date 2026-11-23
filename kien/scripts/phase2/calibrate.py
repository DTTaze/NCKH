"""
Milestone F — Calibration Script.

Runs CV and PaDiM models strictly on the normal validation (val_calibration) set.
Balances pixel sampling per video with fixed RNG seed.
Calibrates frame-level, bottle-level, and pixel-level thresholds with full provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
from tqdm import tqdm
import yaml

from src.phase1.adapter import read_image, read_mask
from src.phase2.calibration import ThresholdCalibrator, save_thresholds
from src.phase2.cv_reference import CVReferenceModel
from src.phase2.manifest import enforce_val_calibration_only, load_manifest_jsonl
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.dataset import SampleLoader
from src.phase2.provenance import validate_run_inputs
from src.phase2.provenance import load_run_metadata, verify_fingerprint
from src.phase2.scoring import pool_anomaly_map


def run_calibrate(config_path: Path, run_dir_override: Path | None = None,
                  device_override: str | None = None) -> None:
    config_path = Path(config_path).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    run_id = cfg_dict.get("run_id", "phase2_run_01")
    paths = cfg_dict.get("paths", {})
    output_base_dir = Path(paths.get("output_base_dir", "output/phase2_baselines")).resolve()

    run_dir = run_dir_override.resolve() if run_dir_override else output_base_dir / run_id
    dataset_dir = run_dir / "dataset"
    validate_run_inputs(run_dir, cfg_dict)
    cv_loader = SampleLoader(dataset_dir, cfg_dict.get("cv", {}).get("img_size"))
    padim_loader = SampleLoader(dataset_dir, cfg_dict.get("padim", {}).get("img_size"))
    artifacts_dir = run_dir / "artifacts"
    if (artifacts_dir / "thresholds.json").exists():
        raise FileExistsError("Existing thresholds.json; use a new run directory")

    manifest_path = dataset_dir / "manifest.jsonl"
    records = load_manifest_jsonl(manifest_path)

    # Load run_metadata
    meta_path = run_dir / "run_metadata.json"
    run_meta = load_run_metadata(meta_path) if meta_path.is_file() else {}

    val_records = [r for r in records if r["split"] == "val_calibration"]
    print(f"==================================================")
    print(f"Phase 2 Milestone F — Calibration on Normal Val")
    print(f"Run Directory:             {run_dir}")
    print(f"Normal Calibration Frames: {len(val_records)}")
    print(f"==================================================")

    if not val_records:
        raise ValueError("No val_calibration records found in manifest!")

    # Strict check: ensure only confirmed normal val_calibration records are used
    enforce_val_calibration_only(val_records, context="Calibration")

    cal_cfg = cfg_dict.get("calibration", {})
    f_quantile = cal_cfg.get("frame_quantile", 0.99)
    b_agg = cal_cfg.get("bottle_aggregation", "max")
    p_pool = cal_cfg.get("primary_pooling", "max")
    top_k = cal_cfg.get("top_k", 50)
    top_pct = cal_cfg.get("top_pct", 0.01)
    px_quantile = cal_cfg.get("pixel_threshold_quantile", 0.999)

    calibrator = ThresholdCalibrator(
        frame_quantile=f_quantile,
        bottle_aggregation=b_agg,
        pixel_threshold_quantile=px_quantile,
        seed=42,
    )

    # 1. Load models with verification
    cv_model = CVReferenceModel()
    cv_model.load(artifacts_dir / "cv_reference.npz", expected_hashes=run_meta)

    padim_model = MaskAwarePaDiM(device=device_override or cfg_dict.get("padim", {}).get("device", "cpu"))
    padim_model.load(artifacts_dir / "padim_stats.pt", expected_hashes=run_meta, expected_img_size=cfg_dict.get("padim", {}).get("img_size"))

    cv_cfg = cfg_dict.get("cv", {})
    cue_weights = {
        "intensity": cv_cfg.get("cues", {}).get("intensity", {}).get("weight", 1.0),
        "gradient": cv_cfg.get("cues", {}).get("gradient", {}).get("weight", 0.0),
        "dog": cv_cfg.get("cues", {}).get("dog", {}).get("weight", 0.0),
        "temporal": cv_cfg.get("cues", {}).get("temporal", {}).get("weight", 0.0),
    }

    # 2. Evaluate CV model on val_calibration
    cv_records: List[Dict[str, Any]] = []
    cv_pixels_by_video: Dict[str, List[float]] = {}

    padim_records: List[Dict[str, Any]] = []
    padim_pixels_by_video: Dict[str, List[float]] = {}

    rng = np.random.RandomState(42)

    print("\nScoring calibration frames with CV Reference...")
    cv_model.reset_temporal_state()
    for r in tqdm(val_records, desc="CV Calibration"):
        img, msk = cv_loader.pair(r)

        pred_cv = cv_model.predict(
            image_bgr=img,
            valid_mask=msk,
            video_id=r["video_id"],
            bottle_id=r["bottle_id"],
            timestamp_ms=r["timestamp_ms"],
            cue_weights=cue_weights,
        )
        pool_cv = pool_anomaly_map(
            pred_cv["anomaly_map"],
            pred_cv["inspectable_mask"],
            primary=p_pool,
            top_k=top_k,
            top_pct=top_pct,
        )
        rec_cv = dict(r)
        rec_cv.update(pool_cv)
        cv_records.append(rec_cv)

        # Collect pixel samples for balanced pixel threshold
        valid_px = pred_cv["anomaly_map"][pred_cv["inspectable_mask"] > 0]
        if valid_px.size > 0:
            sub = rng.choice(valid_px, size=min(100, valid_px.size), replace=False)
            cv_pixels_by_video.setdefault(r["video_id"], []).extend(sub.tolist())

    print("Scoring calibration frames with PaDiM...")
    for r in tqdm(val_records, desc="PaDiM Calibration"):
        img, msk = padim_loader.pair(r)

        pred_padim = padim_model.predict(image_bgr=img, valid_mask=msk)
        pool_padim = pool_anomaly_map(
            pred_padim["anomaly_map"],
            pred_padim["inspectable_mask"],
            primary=p_pool,
            top_k=top_k,
            top_pct=top_pct,
        )
        rec_padim = dict(r)
        rec_padim.update(pool_padim)
        padim_records.append(rec_padim)

        valid_px = pred_padim["anomaly_map"][pred_padim["inspectable_mask"] > 0]
        if valid_px.size > 0:
            sub = rng.choice(valid_px, size=min(100, valid_px.size), replace=False)
            padim_pixels_by_video.setdefault(r["video_id"], []).extend(sub.tolist())

    # Flatten balanced pixel samples across videos
    cv_pixel_samples = []
    padim_pixel_samples = []
    target_samples_per_vid = 500

    for vid, px_list in cv_pixels_by_video.items():
        if len(px_list) > target_samples_per_vid:
            cv_pixel_samples.extend(rng.choice(px_list, size=target_samples_per_vid, replace=False).tolist())
        else:
            cv_pixel_samples.extend(px_list)

    for vid, px_list in padim_pixels_by_video.items():
        if len(px_list) > target_samples_per_vid:
            padim_pixel_samples.extend(rng.choice(px_list, size=target_samples_per_vid, replace=False).tolist())
        else:
            padim_pixel_samples.extend(px_list)

    # 3. Calibrate thresholds with provenance hashes
    prov_hashes = {
        "full_config_hash": run_meta.get("full_config_hash"),
        "preprocessing_hash": run_meta.get("preprocessing_hash"),
        "train_samples_hash": run_meta.get("train_samples_hash"),
        "manifest_hash": run_meta.get("manifest_hash"),
        "splits_hash": run_meta.get("splits_hash"),
    }

    cv_prov = calibrator.calibrate(
        cv_records,
        model_name="CV_Reference",
        valid_pixel_samples=cv_pixel_samples,
        provenance_hashes=prov_hashes,
    )
    padim_prov = calibrator.calibrate(
        padim_records,
        model_name="PaDiM",
        valid_pixel_samples=padim_pixel_samples,
        provenance_hashes=prov_hashes,
    )

    thresholds_data = {
        "run_id": run_id,
        "primary_pooling": p_pool,
        "CV_Reference": cv_prov,
        "PaDiM": padim_prov,
    }

    th_path = artifacts_dir / "thresholds.json"
    save_thresholds(thresholds_data, th_path)

    print("\nCalibration results:")
    print(f"CV Reference:")
    print(f"  Frame threshold  (q={f_quantile}): {cv_prov['frame_threshold']:.3f} | empirical exceed: {cv_prov['empirical_exceed_rate']*100:.1f}%")
    print(f"  Bottle threshold (q={f_quantile}): {cv_prov['bottle_threshold']:.3f}")
    print(f"  Pixel threshold  (q={px_quantile}): {cv_prov['pixel_threshold']:.3f}")
    print(f"PaDiM:")
    print(f"  Frame threshold  (q={f_quantile}): {padim_prov['frame_threshold']:.3f} | empirical exceed: {padim_prov['empirical_exceed_rate']*100:.1f}%")
    print(f"  Bottle threshold (q={f_quantile}): {padim_prov['bottle_threshold']:.3f}")
    print(f"  Pixel threshold  (q={px_quantile}): {padim_prov['pixel_threshold']:.3f}")
    print(f"Saved thresholds to: {th_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Milestone F: Calibrate Thresholds")
    parser.add_argument("--config", type=str, default="configs/phase2_baselines.yaml", help="Path to configuration YAML")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory override")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None,
                        help="Runtime device for PaDiM feature extraction")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else None
    run_calibrate(Path(args.config), run_dir, args.device)


if __name__ == "__main__":
    main()
