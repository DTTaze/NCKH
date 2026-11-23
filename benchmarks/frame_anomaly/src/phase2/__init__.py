"""
Phase 2 package for canonical dataset and anomaly baselines (CV & PaDiM).
"""

from .manifest import (
    FrameManifestRecord,
    validate_sample_contract,
    generate_splits,
    sample_train_records,
    save_manifest_jsonl,
    load_manifest_jsonl,
)
from .dataset import CanonicalLiquidDataset, collate_canonical_batch
from .cv_reference import CVReferenceModel
from .padim_adapter import MaskAwarePaDiM
from .scoring import pool_anomaly_map, extract_candidates
from .calibration import ThresholdCalibrator, save_thresholds, load_thresholds
from .evaluation import (
    aggregate_bottle_scores,
    compute_bottle_metrics,
    create_comparison_dataframe,
)
from .visualization import (
    create_heatmap_overlay,
    draw_candidates,
    create_debug_panel,
)

__all__ = [
    "FrameManifestRecord",
    "validate_sample_contract",
    "generate_splits",
    "sample_train_records",
    "save_manifest_jsonl",
    "load_manifest_jsonl",
    "CanonicalLiquidDataset",
    "collate_canonical_batch",
    "CVReferenceModel",
    "MaskAwarePaDiM",
    "pool_anomaly_map",
    "extract_candidates",
    "ThresholdCalibrator",
    "save_thresholds",
    "load_thresholds",
    "aggregate_bottle_scores",
    "compute_bottle_metrics",
    "create_comparison_dataframe",
    "create_heatmap_overlay",
    "draw_candidates",
    "create_debug_panel",
]
