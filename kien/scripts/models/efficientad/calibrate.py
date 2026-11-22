"""CLI script to calibrate EfficientAD decision threshold on val_calibration normal frames."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.models.efficientad.fit import calibrate_efficientad


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate EfficientAD threshold on val_calibration normal ROIs")
    ap.add_argument("--project", type=Path, default=None)
    ap.add_argument("--config", type=str, default="configs/frame_anomaly_models.yaml")
    ap.add_argument("--study-id", type=str, default=None)
    ap.add_argument("--model-run-id", type=str, default=None)
    ap.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = ap.parse_args()

    calibrate_efficientad(
        project_dir=args.project,
        config_relpath=args.config,
        study_id=args.study_id,
        model_run_id=args.model_run_id,
        device_override=args.device,
    )


if __name__ == "__main__":
    main()
