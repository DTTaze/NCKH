"""
CLI script to execute the Option B Cyclic 5-Fold Cross-Validation
(12 train_normal / 4 val_calibration / 4 test_normal + 36 test_anomaly videos)
across PaDiM, PatchCore, EfficientAD, and Reverse Distillation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.benchmark.kfold import run_cyclic_5fold_benchmark


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cyclic 5-Fold Cross-Validation Benchmark (Option B)")
    parser.add_argument("--config", type=str, default="configs/frame_anomaly_models.yaml")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--no-reuse-fold1", action="store_true", help="Refit Fold 1 from scratch instead of reusing existing checkpoints")
    args = parser.parse_args()

    run_cyclic_5fold_benchmark(
        config_relpath=args.config,
        device_override=args.device,
        reuse_fold1_checkpoints=not args.no_reuse_fold1,
        verbose=True,
    )


if __name__ == "__main__":
    main()
