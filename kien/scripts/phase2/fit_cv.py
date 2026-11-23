"""
Milestone D — Fit Computer Vision Reference Model.

Loads subsampled confirmed train_normal samples, validates against data leakage,
fits pixel-wise robust reference statistics, and saves artifacts/cv_reference.npz with provenance hashes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import yaml

from src.phase1.adapter import read_image, read_mask
from src.phase2.cv_reference import CVReferenceModel
from src.phase2.manifest import enforce_train_normal_only, load_manifest_jsonl
from src.phase2.dataset import SampleLoader
from src.phase2.provenance import validate_run_inputs
from src.phase2.provenance import load_run_metadata, verify_fingerprint


def run_fit_cv(config_path: Path, run_dir_override: Path | None = None) -> None:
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
    if (artifacts_dir / "cv_reference.npz").exists():
        raise FileExistsError("Existing cv_reference.npz; use a new run directory")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = dataset_dir / "manifest.jsonl"
    records = load_manifest_jsonl(manifest_path)

    # Load run_metadata if available for provenance
    meta_path = run_dir / "run_metadata.json"
    run_meta = load_run_metadata(meta_path) if meta_path.is_file() else {}

    # Subsampled training IDs
    train_samp_path = dataset_dir / "train_samples.json"
    if train_samp_path.is_file():
        with open(train_samp_path, "r", encoding="utf-8") as f:
            selected_ids = set(json.load(f).get("selected_sample_ids", []))
    else:
        selected_ids = {r["sample_id"] for r in records if r["split"] == "train_normal"}

    train_records = [r for r in records if r["sample_id"] in selected_ids]
    print(f"==================================================")
    print(f"Phase 2 Milestone D — Fit CV Reference Baseline")
    print(f"Run Directory:        {run_dir}")
    print(f"Training Normal ROIs: {len(train_records)}")
    print(f"==================================================")

    if not train_records:
        raise ValueError("No training records found to fit CV model!")

    # Strict check: ensure only confirmed train_normal records are used
    enforce_train_normal_only(train_records, context="Fit CV")

    # Read training images and masks
    images_bgr = []
    masks = []
    for r in train_records:
        img, msk = cv_loader.pair(r)
        images_bgr.append(img)
        masks.append(msk)

    cv_cfg = cfg_dict.get("cv", {})
    noise_floor = cv_cfg.get("noise_floor", 2.0)
    min_support = cv_cfg.get("min_train_support_count", 5)
    dog_s1 = cv_cfg.get("cues", {}).get("dog", {}).get("sigma1", 1.0)
    dog_s2 = cv_cfg.get("cues", {}).get("dog", {}).get("sigma2", 3.0)
    temp_dt = cv_cfg.get("cues", {}).get("temporal", {}).get("max_dt_ms", 150.0)

    cue_weights = {
        "intensity": cv_cfg.get("cues", {}).get("intensity", {}).get("weight", 1.0),
        "gradient": cv_cfg.get("cues", {}).get("gradient", {}).get("weight", 0.0),
        "dog": cv_cfg.get("cues", {}).get("dog", {}).get("weight", 0.0),
        "temporal": cv_cfg.get("cues", {}).get("temporal", {}).get("weight", 0.0),
    }

    model = CVReferenceModel(
        noise_floor=noise_floor,
        min_support_count=min_support,
        dog_sigma1=dog_s1,
        dog_sigma2=dog_s2,
        temporal_max_dt_ms=temp_dt,
        default_cue_weights=cue_weights,
    )

    fit_metadata: Dict[str, Any] = {
        "run_id": run_id,
        "roi_schema_version": run_meta.get("roi_schema_version", "legacy_png"),
        "train_records_count": len(train_records),
        "full_config_hash": run_meta.get("full_config_hash"),
        "preprocessing_hash": run_meta.get("preprocessing_hash"),
        "manifest_hash": run_meta.get("manifest_hash"),
        "splits_hash": run_meta.get("splits_hash"),
        "train_samples_hash": run_meta.get("train_samples_hash"),
    }

    meta = model.fit(
        images_bgr=images_bgr,
        valid_masks=masks,
        metadata=fit_metadata,
    )

    save_path = artifacts_dir / "cv_reference.npz"
    model.save(save_path)
    print(f"\nCV Reference model fit complete!")
    print(f"Supported pixels: {meta['supported_pixels']}/{meta['input_shape'][0] * meta['input_shape'][1]} ({meta['coverage_ratio'] * 100:.1f}%)")
    print(f"Saved artifacts to: {save_path}")

    # Reload test with verification
    test_model = CVReferenceModel()
    test_model.load(save_path, expected_hashes=fit_metadata if run_meta else None)
    assert test_model.median_intensity is not None, "Reloaded model median intensity is None!"
    print("CV Reference reload and fingerprint verified successfully.")


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Milestone D: Fit CV Baseline")
    parser.add_argument("--config", type=str, default="configs/phase2_baselines.yaml", help="Path to configuration YAML")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory override")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else None
    run_fit_cv(Path(args.config), run_dir)


if __name__ == "__main__":
    main()
