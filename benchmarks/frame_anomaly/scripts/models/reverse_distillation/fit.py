"""CLI script to fit Reverse Distillation on confirmed train_normal ROIs."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.models.reverse_distillation.fit import fit_reverse_distillation


def main() -> None:
    ap = argparse.ArgumentParser(description="Fit Reverse Distillation on Phase 2 train_normal ROIs")
    ap.add_argument("--project", type=Path, default=None)
    ap.add_argument("--config", type=str, default="configs/frame_anomaly_models.yaml")
    ap.add_argument("--study-id", type=str, default=None)
    ap.add_argument("--model-run-id", type=str, default=None)
    ap.add_argument("--device", choices=("cpu", "cuda"), default=None)
    ap.add_argument("--epochs", type=int, default=None)
    args = ap.parse_args()

    fit_reverse_distillation(
        project_dir=args.project,
        config_relpath=args.config,
        study_id=args.study_id,
        model_run_id=args.model_run_id,
        device_override=args.device,
        epochs_override=args.epochs,
    )


if __name__ == "__main__":
    main()
