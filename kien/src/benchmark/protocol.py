"""
Protocol, provenance, environment fingerprinting, and output contract validation
for the frame-level anomaly benchmark (`src.benchmark.protocol`).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from src.benchmark import PRELOADED_OPENMP_PATH
from src.benchmark.data import make_frame_key, normalize_relpath
from src.phase2.provenance import (
    SCHEMA_VERSION,
    atomic_save,
    compute_dict_hash,
    compute_sha256_file,
    get_code_revision,
)

REQUIRED_SCORE_COLUMNS = (
    "model",
    "video",
    "frame_idx",
    "timestamp_ms",
    "category",
    "label",
    "split",
    "score",
    "threshold",
    "pred",
    "score_max",
    "score_top_pct",
    "score_top_k",
    "inspectable_pixels",
    "mask_coverage",
    "latency_ms",
    "split_match_method",
    "preprocess_matches_phase2",
    "annotation_file",
)

REQUIRED_COVERAGE_COLUMNS = (
    "video",
    "split",
    "split_match_method",
    "selected",
    "included",
    "scored",
    "errors",
    "phase2_video_id",
    "preprocess_matches_phase2",
)

REQUIRED_FAILURE_COLUMNS = (
    "video",
    "frame_idx",
    "reason",
)

PROVENANCE_HASH_KEYS = (
    "full_config_hash",
    "preprocessing_hash",
    "manifest_hash",
    "splits_hash",
    "train_samples_hash",
)


def get_package_version(pkg_name: str) -> Optional[str]:
    try:
        return version(pkg_name)
    except PackageNotFoundError:
        return None


def collect_library_versions() -> Dict[str, Optional[str]]:
    packages = (
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "torch",
        "torchvision",
        "opencv-python",
        "PyYAML",
        "matplotlib",
    )
    return {pkg: get_package_version(pkg) for pkg in packages}


def collect_environment_info() -> Dict[str, Any]:
    """Collects Python, OS, CPU/GPU, OpenMP, and library version metadata."""
    cuda_available = bool(torch.cuda.is_available())
    gpu_info: Dict[str, Any] = {"cuda_available": cuda_available}
    if cuda_available:
        gpu_info.update({
            "device_count": int(torch.cuda.device_count()),
            "device_name": str(torch.cuda.get_device_name(0)),
            "device_capability": list(torch.cuda.get_device_capability(0)),
            "supported_arch_list": list(torch.cuda.get_arch_list()),
            "cuda_runtime_version": str(torch.version.cuda),
        })
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "os_name": os.name,
        "kmp_duplicate_lib_ok_set": os.environ.get("KMP_DUPLICATE_LIB_OK"),
        "preloaded_openmp_runtime": PRELOADED_OPENMP_PATH,
        "gpu": gpu_info,
        "library_versions": collect_library_versions(),
    }


def save_json_atomic(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    atomic_save(
        path,
        lambda tmp: tmp.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=str),
            encoding="utf-8",
        ),
    )


def compute_annotations_digest(annotations_dir: Path) -> str:
    """Computes a deterministic SHA-256 digest of all valid annotation JSON files."""
    annotations_dir = Path(annotations_dir).resolve()
    candidates = sorted(p for p in annotations_dir.rglob("*.json") if "_cache" not in p.parts)
    h = hashlib.sha256()
    for p in candidates:
        rel = normalize_relpath(str(p.relative_to(annotations_dir)))
        h.update(rel.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def verify_provenance_hashes(
    actual_hashes: Dict[str, Any],
    expected_hashes: Dict[str, Any],
    context: str = "Artifact",
) -> None:
    """
    Strictly verifies that all required provenance hashes match between
    an artifact/checkpoint/calibration and the Phase 2 run metadata.
    """
    for key in PROVENANCE_HASH_KEYS:
        exp_v = expected_hashes.get(key)
        act_v = actual_hashes.get(key)
        if exp_v is None or act_v is None:
            raise ValueError(f"[{context}] Missing required provenance hash '{key}'")
        if str(exp_v) != str(act_v):
            raise ValueError(
                f"[{context}] Provenance hash mismatch for '{key}':\n"
                f"  expected={exp_v}\n"
                f"  actual={act_v}"
            )


def build_protocol_record(
    *,
    study_id: str,
    study_status: str,
    model_name: str,
    model_run_id: str,
    phase2_run_id: str,
    provenance_hashes: Dict[str, Any],
    annotation_digest: str,
    model_config: Dict[str, Any],
    checkpoint_sha256: str,
    calibration_sha256: str,
    scores_sha256: str,
    device: str,
    dtype: str,
    input_size: Sequence[int],
    fill_rule: str,
    primary_pooling: str,
    frame_quantile: float,
    threshold: float,
    threshold_source: str,
    n_test_videos: int,
    n_test_frames: int,
    n_failed_frames: int,
    runtime_seconds: float,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Constructs the standardized `protocol.json` content for a model benchmark run."""
    if study_status not in ("pilot", "untouched_holdout"):
        raise ValueError(f"study_status must be 'pilot' or 'untouched_holdout', got {study_status!r}")

    record: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": str(study_id),
        "study_status": str(study_status),
        "model_name": str(model_name),
        "model_run_id": str(model_run_id),
        "phase2_run_id": str(phase2_run_id),
        "code_revision": get_code_revision(),
        "provenance_hashes": dict(provenance_hashes),
        "annotation_digest": str(annotation_digest),
        "model_config_hash": compute_dict_hash(model_config),
        "model_config": dict(model_config),
        "checkpoint_sha256": str(checkpoint_sha256),
        "calibration_sha256": str(calibration_sha256),
        "test_frame_scores_sha256": str(scores_sha256),
        "device": str(device),
        "dtype": str(dtype),
        "input_size": [int(input_size[0]), int(input_size[1])],
        "color_space": "RGB",
        "fill_rule": str(fill_rule),
        "mask_policy": "valid_liquid_mask_and_patch_support_mask",
        "primary_pooling": str(primary_pooling),
        "frame_quantile": float(frame_quantile),
        "threshold": float(threshold),
        "threshold_source": str(threshold_source),
        "n_test_videos": int(n_test_videos),
        "n_test_frames": int(n_test_frames),
        "n_failed_frames": int(n_failed_frames),
        "runtime_seconds": round(float(runtime_seconds), 3),
        "library_versions": collect_library_versions(),
        "preloaded_openmp_runtime": PRELOADED_OPENMP_PATH,
    }
    if extra_metadata:
        record["extra_metadata"] = dict(extra_metadata)
    return record


def validate_scores_dataframe(
    scores_df: pd.DataFrame,
    expected_model: Optional[str] = None,
    expected_threshold: Optional[float] = None,
) -> None:
    """
    Validates `test_frame_scores.csv` against the Section 4 output contract:
    - Required columns present
    - Non-empty
    - Single model (if `expected_model` is provided)
    - Unique `(model, normalized_video, frame_idx)` keys
    - Finite continuous `score`, `threshold`, `score_max`, `score_top_pct`, `score_top_k`
    - Binary `label` and `pred` in `{0, 1}`
    - Exact invariant `pred == (score >= threshold)`
    """
    missing = set(REQUIRED_SCORE_COLUMNS) - set(scores_df.columns)
    if missing:
        raise ValueError(f"test_frame_scores.csv missing required columns: {sorted(missing)}")
    if scores_df.empty:
        raise ValueError("test_frame_scores.csv is empty")

    if expected_model is not None:
        models_found = sorted(scores_df["model"].astype(str).unique().tolist())
        if models_found != [expected_model]:
            raise ValueError(f"Expected model {[expected_model]}, found {models_found}")

    # Check duplicate keys after canonical normalization
    norm_keys = [
        (str(m), *make_frame_key(str(v), int(f)))
        for m, v, f in zip(scores_df["model"], scores_df["video"], scores_df["frame_idx"])
    ]
    if len(norm_keys) != len(set(norm_keys)):
        raise ValueError(f"Duplicate (model, video, frame_idx) rows detected in scores DataFrame")

    for col in ("score", "threshold", "score_max", "score_top_pct", "score_top_k", "mask_coverage"):
        vals = scores_df[col].to_numpy(dtype=float)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Non-finite values detected in column '{col}'")

    labels = scores_df["label"].to_numpy(dtype=int)
    if not set(np.unique(labels)).issubset({0, 1}):
        raise ValueError(f"Invalid label values in test_frame_scores.csv: {sorted(set(np.unique(labels)))}")

    preds = scores_df["pred"].to_numpy(dtype=int)
    if not set(np.unique(preds)).issubset({0, 1}):
        raise ValueError(f"Invalid pred values in test_frame_scores.csv: {sorted(set(np.unique(preds)))}")

    scores_arr = scores_df["score"].to_numpy(dtype=float)
    thresh_arr = scores_df["threshold"].to_numpy(dtype=float)

    if expected_threshold is not None:
        if not np.allclose(thresh_arr, float(expected_threshold), rtol=1e-6, atol=1e-6):
            raise ValueError(
                f"Row threshold in test_frame_scores.csv does not match calibration threshold {expected_threshold}"
            )

    expected_preds = (scores_arr >= thresh_arr).astype(int)
    if not np.array_equal(preds, expected_preds):
        bad_idx = np.where(preds != expected_preds)[0][:5]
        raise ValueError(
            f"Prediction invariant violation: `pred != (score >= threshold)` at rows {bad_idx.tolist()}"
        )

    inspectable_px = scores_df["inspectable_pixels"].to_numpy(dtype=int)
    if np.any(inspectable_px <= 0):
        raise ValueError("test_frame_scores.csv contains rows with <= 0 inspectable_pixels")


def verify_model_artifact_directory(
    artifact_dir: Path,
    expected_model: str,
    expected_provenance_hashes: Optional[Dict[str, Any]] = None,
    require_zero_failed_frames: bool = True,
) -> Dict[str, Any]:
    """
    Verifies a model's output directory against the full Section 4 contract:
    - `checkpoint/`
    - `calibration.json`
    - `test_frame_scores.csv`
    - `coverage_by_video.csv`
    - `failed_frames.csv`
    - `protocol.json`
    """
    artifact_dir = Path(artifact_dir).resolve()
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"Model artifact directory not found: {artifact_dir}")

    ckpt_dir = artifact_dir / "checkpoint"
    cal_path = artifact_dir / "calibration.json"
    scores_path = artifact_dir / "test_frame_scores.csv"
    cov_path = artifact_dir / "coverage_by_video.csv"
    fail_path = artifact_dir / "failed_frames.csv"
    proto_path = artifact_dir / "protocol.json"

    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"[{expected_model}] Missing checkpoint/ directory in {artifact_dir}")
    for req_file in (cal_path, scores_path, cov_path, fail_path, proto_path):
        if not req_file.is_file():
            raise FileNotFoundError(f"[{expected_model}] Missing required artifact file: {req_file}")

    calibration = json.loads(cal_path.read_text(encoding="utf-8"))
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))
    scores_df = pd.read_csv(scores_path)
    coverage_df = pd.read_csv(cov_path)
    failed_df = pd.read_csv(fail_path)

    if calibration.get("source_split") != "val_calibration":
        raise ValueError(
            f"[{expected_model}] Invalid calibration source_split: {calibration.get('source_split')!r}; "
            "must be 'val_calibration'"
        )
    threshold = float(calibration["frame_threshold"])
    if not np.isfinite(threshold):
        raise ValueError(f"[{expected_model}] Non-finite calibration threshold: {threshold}")

    validate_scores_dataframe(scores_df, expected_model=expected_model, expected_threshold=threshold)

    missing_cov = set(REQUIRED_COVERAGE_COLUMNS) - set(coverage_df.columns)
    if missing_cov:
        raise ValueError(f"[{expected_model}] coverage_by_video.csv missing columns: {sorted(missing_cov)}")

    missing_fail = set(REQUIRED_FAILURE_COLUMNS) - set(failed_df.columns)
    if missing_fail:
        raise ValueError(f"[{expected_model}] failed_frames.csv missing columns: {sorted(missing_fail)}")

    if require_zero_failed_frames:
        if not failed_df.empty:
            raise ValueError(
                f"[{expected_model}] failed_frames.csv is non-empty ({len(failed_df)} failed frames)"
            )
        included_cov = coverage_df[coverage_df["included"] == True]
        if included_cov.empty:
            raise ValueError(f"[{expected_model}] No included videos in coverage_by_video.csv")
        if (included_cov["selected"] != included_cov["scored"]).any() or (included_cov["errors"] != 0).any():
            bad_vids = included_cov.loc[
                (included_cov["selected"] != included_cov["scored"]) | (included_cov["errors"] != 0),
                "video",
            ].tolist()
            raise ValueError(f"[{expected_model}] Incomplete video coverage for: {bad_vids[:5]}")

    if expected_provenance_hashes is not None:
        verify_provenance_hashes(
            calibration.get("provenance_hashes", {}),
            expected_provenance_hashes,
            context=f"{expected_model}.calibration",
        )
        verify_provenance_hashes(
            protocol.get("provenance_hashes", {}),
            expected_provenance_hashes,
            context=f"{expected_model}.protocol",
        )

    # Verify SHA-256 integrity of calibration.json and test_frame_scores.csv recorded in protocol.json
    actual_cal_sha = compute_sha256_file(cal_path)
    actual_scores_sha = compute_sha256_file(scores_path)
    if protocol.get("calibration_sha256") != actual_cal_sha:
        raise ValueError(f"[{expected_model}] protocol.json calibration_sha256 mismatch with calibration.json")
    if protocol.get("test_frame_scores_sha256") != actual_scores_sha:
        raise ValueError(
            f"[{expected_model}] protocol.json test_frame_scores_sha256 mismatch with test_frame_scores.csv"
        )

    return {
        "artifact_dir": artifact_dir,
        "calibration": calibration,
        "protocol": protocol,
        "scores_df": scores_df,
        "coverage_df": coverage_df,
        "failed_df": failed_df,
    }
