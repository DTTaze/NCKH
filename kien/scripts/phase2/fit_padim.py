"""
Milestone E — Fit PaDiM Anomaly Detector.

Loads subsampled confirmed train_normal samples, validates against data leakage,
fits mask-aware patch Gaussian distributions, saves artifacts/padim_stats.pt,
and validates reload tolerance and provenance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import yaml

from src.phase1.adapter import read_image, read_mask
from src.phase2.manifest import enforce_train_normal_only, load_manifest_jsonl
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.dataset import SampleLoader
from src.phase2.provenance import validate_run_inputs
from src.phase2.provenance import load_run_metadata, verify_fingerprint


def run_fit_padim(config_path: Path, run_dir_override: Path | None = None,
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
    if (artifacts_dir / "padim_stats.pt").exists():
        raise FileExistsError("Existing padim_stats.pt; use a new run directory")
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = dataset_dir / "manifest.jsonl"
    records = load_manifest_jsonl(manifest_path)

    # Load run_metadata if available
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
    print(f"Phase 2 Milestone E — Fit PaDiM Baseline")
    print(f"Run Directory:        {run_dir}")
    print(f"Training Normal ROIs: {len(train_records)}")
    print(f"==================================================")

    if not train_records:
        raise ValueError("No training records found to fit PaDiM model!")

    # Strict check: ensure only confirmed train_normal records are used
    enforce_train_normal_only(train_records, context="Fit PaDiM")

    padim_cfg = cfg_dict.get("padim", {})
    img_size = tuple(padim_cfg.get("img_size", [512, 256]))
    d_dim = padim_cfg.get("d_dim", 100)
    seed = padim_cfg.get("random_seed", 1024)
    epsilon = padim_cfg.get("epsilon", 0.01)
    sigma = padim_cfg.get("gaussian_sigma", 0.0)
    dev = device_override or padim_cfg.get("device", "cuda")
    b_size = padim_cfg.get("batch_size", 16)
    min_patch_valid = padim_cfg.get("min_patch_valid_ratio", 0.5)
    min_patch_support = padim_cfg.get("min_patch_support_ratio", 0.5)
    fill_rule = padim_cfg.get("fill_rule", "zero")

    # Fail before loading hundreds of ROI images when the CUDA wheel is incompatible.
    MaskAwarePaDiM._resolve_device(dev)

    images_bgr = []
    masks = []
    for r in train_records:
        img, msk = padim_loader.pair(r)
        images_bgr.append(img)
        masks.append(msk)

    model = MaskAwarePaDiM(
        d_dim=d_dim,
        img_size=img_size,
        device=dev,
        random_seed=seed,
        epsilon=epsilon,
        gaussian_sigma=sigma,
        min_patch_valid_ratio=min_patch_valid,
        min_patch_support_ratio=min_patch_support,
        fill_rule=fill_rule,
    )

    fit_metadata: Dict[str, Any] = {
        "run_id": run_id,
        "roi_schema_version": run_meta.get("roi_schema_version", "legacy_png"),
        "fit_feature_device": str(model.device),
        "train_records_count": len(train_records),
        "full_config_hash": run_meta.get("full_config_hash"),
        "preprocessing_hash": run_meta.get("preprocessing_hash"),
        "manifest_hash": run_meta.get("manifest_hash"),
        "splits_hash": run_meta.get("splits_hash"),
        "train_samples_hash": run_meta.get("train_samples_hash"),
    }

    meta = model.fit(
        images_bgr=images_bgr,
        masks=masks,
        batch_size=b_size,
        metadata=fit_metadata,
    )

    save_path = artifacts_dir / "padim_stats.pt"
    model.save(save_path)
    print(f"\nPaDiM fitting complete!")
    print(f"Patch grid:         {meta['patch_grid']} (total: {meta['total_patches']})")
    print(f"Supported patches:  {meta['supported_patches']} ({meta['support_ratio'] * 100:.1f}%)")
    print(f"Saved artifacts to: {save_path}")

    # Smoke test reload tolerance & provenance verification
    print("Running reload tolerance and fingerprint smoke test...")
    test_sample = images_bgr[0]
    test_mask = masks[0]
    out1 = model.predict(test_sample, test_mask)

    reloaded = MaskAwarePaDiM(
        d_dim=d_dim,
        img_size=img_size,
        device=str(model.device),
        random_seed=seed,
        fill_rule=fill_rule,
    )
    reloaded.load(
        save_path,
        expected_hashes=fit_metadata if run_meta else None,
        expected_img_size=img_size,
    )
    out2 = reloaded.predict(test_sample, test_mask)

    max_diff = float(np.max(np.abs(out1["anomaly_map"] - out2["anomaly_map"])))
    print(f"Max prediction difference between original and reloaded: {max_diff:.2e}")
    assert max_diff < 1e-4, f"Reload difference exceeds tolerance: {max_diff}"
    print("PaDiM reload smoke test passed!")


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Milestone E: Fit PaDiM Baseline")
    parser.add_argument("--config", type=str, default="configs/phase2_baselines.yaml", help="Path to configuration YAML")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory override")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None,
                        help="Runtime device for feature extraction; leaves experiment config fingerprint unchanged")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else None
    run_fit_padim(Path(args.config), run_dir, args.device)


if __name__ == "__main__":
    main()
