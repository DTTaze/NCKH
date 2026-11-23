"""CLI script to score all test frames using fitted and calibrated EfficientAD."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.models.efficientad.fit import score_efficientad


def main() -> None:
    ap = argparse.ArgumentParser(description="Score all test frames with EfficientAD")
    ap.add_argument("--project", type=Path, default=None)
    ap.add_argument("--config", type=str, default="configs/frame_anomaly_models.yaml")
    ap.add_argument("--study-id", type=str, default=None)
    ap.add_argument("--model-run-id", type=str, default=None)
    ap.add_argument("--device", choices=("cpu", "cuda"), default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()

    score_efficientad(
        project_dir=args.project,
        config_relpath=args.config,
        study_id=args.study_id,
        model_run_id=args.model_run_id,
        device_override=args.device,
        max_frames=args.max_frames,
        use_roi_cache=not args.no_cache,
        verbose=True,
    )


if __name__ == "__main__":
    main()
