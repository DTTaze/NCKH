"""
Multi-model artifact verification, paired frame alignment, provenance table
builder, and comparison analysis (`src.benchmark.comparison`).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from phase3_frame_benchmark import TEST_SPLITS
from src.benchmark import (
    CV_BASELINE_MODELS,
    MODEL_KEY_TO_FOLDER,
    PRIMARY_ANOMALY_MODELS,
)
from src.benchmark.data import (
    get_comparison_dir,
    get_model_artifact_dir,
    get_phase2_run_dir,
    load_benchmark_config,
    load_phase2_config,
    load_phase2_dataset_bundle,
    make_frame_key,
    normalize_relpath,
)
from src.benchmark.metrics import (
    compute_model_metrics_tables,
    paired_cluster_bootstrap,
)
from src.benchmark.protocol import (
    PROVENANCE_HASH_KEYS,
    collect_library_versions,
    save_json_atomic,
    verify_model_artifact_directory,
)
from src.phase2.provenance import compute_sha256_file


def check_model_artifacts_status(
    project_dir: Path,
    cfg_bench: Optional[Dict[str, Any]] = None,
    study_id: Optional[str] = None,
    models: Sequence[str] = PRIMARY_ANOMALY_MODELS,
) -> pd.DataFrame:
    """
    Returns a detailed status DataFrame of required artifacts for each of the
    four primary anomaly models so notebook 04 can display exactly what exists
    or which model/script needs to be run.
    """
    project_dir = Path(project_dir).resolve()
    if cfg_bench is None:
        cfg_bench = load_benchmark_config(project_dir)

    rows: List[Dict[str, Any]] = []
    for model_name in models:
        art_dir = get_model_artifact_dir(project_dir, cfg_bench, model_name, study_id=study_id)
        required_files = {
            "checkpoint": art_dir / "checkpoint",
            "calibration.json": art_dir / "calibration.json",
            "test_frame_scores.csv": art_dir / "test_frame_scores.csv",
            "coverage_by_video.csv": art_dir / "coverage_by_video.csv",
            "failed_frames.csv": art_dir / "failed_frames.csv",
            "protocol.json": art_dir / "protocol.json",
        }
        missing = [
            name for name, p in required_files.items()
            if (not p.is_dir() if name == "checkpoint" else not p.is_file())
        ]
        rows.append({
            "model": model_name,
            "ready": len(missing) == 0,
            "missing_artifacts": ", ".join(missing) if missing else "",
            "artifact_dir": str(art_dir),
        })
    return pd.DataFrame(rows)


def _filter_official_test_frames(scores_df: pd.DataFrame) -> pd.DataFrame:
    df = scores_df[
        scores_df["split"].isin(TEST_SPLITS)
        & (scores_df["split_match_method"] == "full_path")
        & (scores_df["preprocess_matches_phase2"] == True)
    ].copy()
    df["norm_video"] = [normalize_relpath(str(v)) for v in df["video"]]
    df["frame_idx"] = df["frame_idx"].astype(int)
    return df


def load_and_verify_primary_models(
    project_dir: Path,
    cfg_bench: Optional[Dict[str, Any]] = None,
    study_id: Optional[str] = None,
    models: Sequence[str] = PRIMARY_ANOMALY_MODELS,
) -> Dict[str, Any]:
    """
    Loads and strictly cross-verifies all 4 primary anomaly models (`PaDiM`,
    `PatchCore`, `EfficientAD`, `Reverse_Distillation`):
    - Checks every model's artifact contract (`checkpoint/`, `calibration.json`,
      `test_frame_scores.csv`, `coverage_by_video.csv`, `failed_frames.csv`, `protocol.json`).
    - If any model or file is missing, raises a clear `FileNotFoundError` listing
      the missing model(s) and file(s).
    - Cross-verifies Phase 2 provenance hashes, annotation digest, input shape `[512, 256]`,
      fill rule, pooling (`max`), calibration source (`val_calibration`, quantile `0.99`),
      and study status (`pilot` vs `untouched_holdout`).
    - Verifies that all 4 models scored the **exact same set of frame keys**
      `(norm_video, frame_idx)` with identical `label`, `split`, `category`, and `timestamp_ms`.
    """
    project_dir = Path(project_dir).resolve()
    if cfg_bench is None:
        cfg_bench = load_benchmark_config(project_dir)
    cfg2 = load_phase2_config(project_dir, cfg_bench)
    run_dir = get_phase2_run_dir(project_dir, cfg_bench)
    phase2_bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    expected_hashes = phase2_bundle["provenance_hashes"]

    models = list(models)
    status_df = check_model_artifacts_status(project_dir, cfg_bench, study_id=study_id, models=models)
    not_ready = status_df[~status_df["ready"]]
    if not not_ready.empty:
        details = "; ".join(
            f"{row.model} (missing: {row.missing_artifacts} in {row.artifact_dir})"
            for _, row in not_ready.iterrows()
        )
        raise FileNotFoundError(
            f"Cannot build primary 4-model comparison table because artifacts are incomplete: {details}"
        )

    verified_bundles: Dict[str, Dict[str, Any]] = {}
    for model_name in models:
        art_dir = get_model_artifact_dir(project_dir, cfg_bench, model_name, study_id=study_id)
        verified_bundles[model_name] = verify_model_artifact_directory(
            artifact_dir=art_dir,
            expected_model=model_name,
            expected_provenance_hashes=expected_hashes,
            require_zero_failed_frames=True,
        )

    # Cross-check protocol consistency across all 4 models
    ref_model = models[0]
    ref_bundle = verified_bundles[ref_model]
    ref_proto = ref_bundle["protocol"]
    ref_cal = ref_bundle["calibration"]

    for model_name in models[1:]:
        proto = verified_bundles[model_name]["protocol"]
        cal = verified_bundles[model_name]["calibration"]

        for key in ("study_id", "study_status", "phase2_run_id", "input_size", "fill_rule", "primary_pooling"):
            if proto.get(key) != ref_proto.get(key):
                raise ValueError(
                    f"Protocol mismatch for '{key}' between {ref_model} ({ref_proto.get(key)}) "
                    f"and {model_name} ({proto.get(key)})"
                )
        if proto.get("annotation_digest") != ref_proto.get("annotation_digest"):
            raise ValueError(
                f"Annotation digest mismatch between {ref_model} and {model_name}; "
                "annotations changed between runs!"
            )
        if cal.get("source_split") != "val_calibration" or ref_cal.get("source_split") != "val_calibration":
            raise ValueError("All models must calibrate thresholds strictly on 'val_calibration'")
        if not np.isclose(
            float(cal.get("target_frame_quantile", 0.99)),
            float(ref_cal.get("target_frame_quantile", 0.99)),
        ):
            raise ValueError(
                f"Calibration quantile mismatch between {ref_model} and {model_name}"
            )

    # Cross-check exact frame keys, labels, splits, categories, and timestamps
    filtered_by_model: Dict[str, pd.DataFrame] = {}
    for model_name in models:
        df_off = _filter_official_test_frames(verified_bundles[model_name]["scores_df"])
        if df_off.empty:
            raise ValueError(f"[{model_name}] No official matched test frames found")
        filtered_by_model[model_name] = df_off

    ref_df = filtered_by_model[ref_model].set_index(["norm_video", "frame_idx"]).sort_index()
    if ref_df["label"].nunique() != 2:
        raise ValueError("Official test set must contain both normal (0) and anomaly (1) frames")

    for model_name in models[1:]:
        part = filtered_by_model[model_name].set_index(["norm_video", "frame_idx"]).sort_index()
        if not part.index.equals(ref_df.index):
            only_ref = ref_df.index.difference(part.index)[:5].tolist()
            only_mod = part.index.difference(ref_df.index)[:5].tolist()
            raise ValueError(
                f"Paired frame key mismatch between {ref_model} and {model_name}: "
                f"only_in_{ref_model}={only_ref}, only_in_{model_name}={only_mod}"
            )
        for col in ("label", "split", "category"):
            if not part[col].equals(ref_df[col]):
                raise ValueError(f"Paired column '{col}' differs between {ref_model} and {model_name}")
        if "timestamp_ms" in part.columns and "timestamp_ms" in ref_df.columns:
            t_ref = pd.to_numeric(ref_df["timestamp_ms"], errors="coerce").fillna(0.0).to_numpy()
            t_mod = pd.to_numeric(part["timestamp_ms"], errors="coerce").fillna(0.0).to_numpy()
            if not np.allclose(t_ref, t_mod, rtol=1e-4, atol=1e-2):
                raise ValueError(f"Paired timestamp_ms differs between {ref_model} and {model_name}")

    combined_scores = pd.concat(
        [filtered_by_model[m].drop(columns=["norm_video"]) for m in models],
        ignore_index=True,
    )

    return {
        "models": models,
        "verified_bundles": verified_bundles,
        "combined_scores": combined_scores,
        "reference_coverage": ref_bundle["coverage_df"],
        "provenance_hashes": expected_hashes,
        "study_id": str(ref_proto["study_id"]),
        "study_status": str(ref_proto["study_status"]),
        "phase2_run_id": str(ref_proto["phase2_run_id"]),
    }


def load_cv_baseline_scores(
    project_dir: Path,
    cfg_bench: Dict[str, Any],
    reference_frame_index: pd.Index,
    reference_labels: pd.Series,
    cv_models: Sequence[str] = CV_BASELINE_MODELS,
) -> Optional[pd.DataFrame]:
    """
    Loads the auxiliary CV baseline rows (`CV_Reference`, `CV_Gradient`, `CV_DoG`)
    from `output/phase3_frame_benchmark/<phase2_run_id>/frame_scores.csv` and verifies
    that they cover the exact same `(norm_video, frame_idx)` keys and labels as the
    4 primary anomaly models.
    """
    project_dir = Path(project_dir).resolve()
    run_id = str(cfg_bench.get("phase2_run_id", "phase2_run_02"))
    p3_base = Path(cfg_bench.get("paths", {}).get("phase3_output_base_dir", "output/phase3_frame_benchmark"))
    if not p3_base.is_absolute():
        p3_base = project_dir / p3_base
    p3_scores_path = p3_base / run_id / "frame_scores.csv"
    if not p3_scores_path.is_file():
        return None

    raw = pd.read_csv(p3_scores_path)
    cv_df = raw[raw["model"].isin(cv_models)].copy()
    if cv_df.empty:
        return None

    cv_off = _filter_official_test_frames(cv_df)
    for m in cv_models:
        part = cv_off[cv_off["model"] == m].set_index(["norm_video", "frame_idx"]).sort_index()
        if not part.index.equals(reference_frame_index):
            raise ValueError(f"Auxiliary CV baseline '{m}' frame keys do not match primary anomaly models")
        if not part["label"].equals(reference_labels):
            raise ValueError(f"Auxiliary CV baseline '{m}' labels do not match primary anomaly models")

    return cv_off.drop(columns=["norm_video"]).reset_index(drop=True)


def build_provenance_summary_table(
    verified_bundles: Dict[str, Dict[str, Any]],
    models: Sequence[str] = PRIMARY_ANOMALY_MODELS,
) -> pd.DataFrame:
    """
    Builds the side-by-side configuration & provenance table for the 4 primary
    anomaly models required by Section 6 of the plan.
    """
    rows: List[Dict[str, Any]] = []
    for model_name in models:
        b = verified_bundles[model_name]
        proto = b["protocol"]
        cal = b["calibration"]
        m_cfg = proto.get("model_config", {})
        ckpt_dir = b["artifact_dir"] / "checkpoint"
        ckpt_meta_path = ckpt_dir / "checkpoint_meta.json"
        ckpt_meta = json.loads(ckpt_meta_path.read_text(encoding="utf-8")) if ckpt_meta_path.is_file() else {}

        backbone = (
            ckpt_meta.get("backbone")
            or m_cfg.get("backbone")
            or m_cfg.get("teacher_backbone")
            or "resnet18"
        )
        pretrained = (
            ckpt_meta.get("pretrained_weights")
            or m_cfg.get("pretrained_weights")
            or "torchvision.models.ResNet18_Weights.DEFAULT"
        )
        train_samples = int(ckpt_meta.get("train_samples_count", 439))
        internal_norm_info = ckpt_meta.get("internal_normalization_note", "none")

        rows.append({
            "study_status": proto.get("study_status", "pilot"),
            "model": model_name,
            "model_run_id": proto.get("model_run_id"),
            "backbone": backbone,
            "pretrained_source": pretrained,
            "input_shape": f"{proto['input_size'][0]}x{proto['input_size'][1]}",
            "fill_rule": proto.get("fill_rule", "zero"),
            "train_normal_samples": train_samples,
            "internal_stats_source": internal_norm_info,
            "threshold_source": f"{cal.get('source_split')} (q={cal.get('target_frame_quantile')}, {cal.get('inspectable_frames')} frames / {cal.get('calibration_videos_count')} videos)",
            "locked_threshold": float(cal["frame_threshold"]),
            "primary_pooling": proto.get("primary_pooling", "max"),
            "device": proto.get("device"),
            "mean_latency_ms": proto.get("extra_metadata", {}).get("mean_latency_ms"),
            "runtime_seconds": proto.get("runtime_seconds"),
            "checkpoint_sha256_short": str(proto.get("checkpoint_sha256", ""))[:12],
        })
    return pd.DataFrame(rows)


def compare_error_overlap_with_padim(
    combined_scores: pd.DataFrame,
    models: Sequence[str] = PRIMARY_ANOMALY_MODELS,
    reference_model: str = "PaDiM",
) -> pd.DataFrame:
    """
    Compares frame-level decisions across the 4 primary anomaly models on the
    exact same `(video, frame_idx)` key to show how many frames missed by PaDiM (FN)
    were caught by each new model, and how many false alarms (FP) overlap.
    """
    piv_pred = combined_scores.pivot(index=["video", "frame_idx", "category", "label"], columns="model", values="pred")
    ref_pred = piv_pred[reference_model]
    labels = piv_pred.index.get_level_values("label").to_numpy(dtype=int)

    ref_fn_mask = (labels == 1) & (ref_pred == 0)
    ref_tp_mask = (labels == 1) & (ref_pred == 1)
    ref_fp_mask = (labels == 0) & (ref_pred == 1)

    rows: List[Dict[str, Any]] = []
    for m in models:
        if m == reference_model:
            continue
        m_pred = piv_pred[m]
        recovered_fn = int(np.sum(ref_fn_mask & (m_pred == 1)))
        lost_tp = int(np.sum(ref_tp_mask & (m_pred == 0)))
        shared_fn = int(np.sum(ref_fn_mask & (m_pred == 0)))
        shared_fp = int(np.sum(ref_fp_mask & (m_pred == 1)))
        rows.append({
            "model": m,
            "reference_model": reference_model,
            "padim_fn_total": int(np.sum(ref_fn_mask)),
            "recovered_padim_fn": recovered_fn,
            "lost_padim_tp": lost_tp,
            "net_positive_gain_vs_padim": recovered_fn - lost_tp,
            "shared_fn_with_padim": shared_fn,
            "shared_fp_with_padim": shared_fp,
        })
    return pd.DataFrame(rows)


def run_multi_model_comparison(
    project_dir: Path,
    cfg_bench: Optional[Dict[str, Any]] = None,
    study_id: Optional[str] = None,
    bootstrap_replicates: int = 1000,
    seed: int = 2026,
    include_cv_baselines: bool = True,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Runs the complete paired comparison across the 4 primary anomaly models
    (`PaDiM`, `PatchCore`, `EfficientAD`, `Reverse_Distillation`) and builds
    the auxiliary CV baseline comparison table (`CV_Reference`, `CV_Gradient`, `CV_DoG`).
    Writes all outputs to `output/model_benchmark/<study_id>/comparison/`.
    """
    project_dir = Path(project_dir).resolve()
    if cfg_bench is None:
        cfg_bench = load_benchmark_config(project_dir)

    primary_models = list(
        cfg_bench.get("evaluation", {}).get("primary_models", list(PRIMARY_ANOMALY_MODELS))
    )
    cv_models = list(
        cfg_bench.get("evaluation", {}).get("cv_baseline_models", list(CV_BASELINE_MODELS))
    )

    loaded = load_and_verify_primary_models(
        project_dir=project_dir,
        cfg_bench=cfg_bench,
        study_id=study_id,
        models=primary_models,
    )
    study_status = loaded["study_status"]
    sid = loaded["study_id"]
    combined_primary_scores = loaded["combined_scores"]
    verified_bundles = loaded["verified_bundles"]

    comp_dir = Path(output_dir).resolve() if output_dir else get_comparison_dir(project_dir, cfg_bench, study_id=sid)
    comp_dir.mkdir(parents=True, exist_ok=True)

    primary_boot = paired_cluster_bootstrap(
        scores_df=combined_primary_scores,
        models=primary_models,
        reference_model="PaDiM",
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
        cluster_col="video",
        study_status=study_status,
    )

    provenance_table = build_provenance_summary_table(verified_bundles, models=primary_models)
    error_overlap_table = compare_error_overlap_with_padim(
        combined_primary_scores,
        models=primary_models,
        reference_model="PaDiM",
    )

    # Auxiliary CV baseline table
    ref_part = _filter_official_test_frames(
        combined_primary_scores[combined_primary_scores["model"] == "PaDiM"]
    ).set_index(["norm_video", "frame_idx"]).sort_index()

    cv_scores_df: Optional[pd.DataFrame] = None
    cv_tables: Dict[str, pd.DataFrame] = {}
    if include_cv_baselines:
        cv_scores_df = load_cv_baseline_scores(
            project_dir=project_dir,
            cfg_bench=cfg_bench,
            reference_frame_index=ref_part.index,
            reference_labels=ref_part["label"],
            cv_models=cv_models,
        )
        if cv_scores_df is not None:
            padim_plus_cv = pd.concat(
                [
                    combined_primary_scores[combined_primary_scores["model"] == "PaDiM"],
                    cv_scores_df,
                ],
                ignore_index=True,
            )
            cv_boot = paired_cluster_bootstrap(
                scores_df=padim_plus_cv,
                models=["PaDiM", *cv_models],
                reference_model="PaDiM",
                bootstrap_replicates=bootstrap_replicates,
                seed=seed,
                cluster_col="video",
                study_status=study_status,
            )
            cv_tables = {
                "cv_baseline_frame_metrics": cv_boot["frame_metrics"][cv_boot["frame_metrics"]["model"].isin(cv_models)].reset_index(drop=True),
                "cv_baseline_cluster_ci": cv_boot["cluster_ci"][cv_boot["cluster_ci"]["model"].isin(cv_models)].reset_index(drop=True),
                "cv_baseline_paired_differences_vs_padim": cv_boot["paired_differences"],
            }

    tables: Dict[str, pd.DataFrame] = {
        "primary_frame_metrics": primary_boot["frame_metrics"],
        "primary_cluster_ci": primary_boot["cluster_ci"],
        "primary_paired_differences": primary_boot["paired_differences"],
        "primary_by_category": primary_boot["by_category"],
        "primary_by_video_diagnostic": primary_boot["by_video_diagnostic"],
        "primary_provenance_table": provenance_table,
        "primary_error_overlap_vs_padim": error_overlap_table,
        "test_coverage": loaded["reference_coverage"],
        **cv_tables,
    }

    for name, table in tables.items():
        table.to_csv(comp_dir / f"{name}.csv", index=False, encoding="utf-8-sig")

    all_scores = (
        pd.concat([combined_primary_scores, cv_scores_df], ignore_index=True)
        if cv_scores_df is not None
        else combined_primary_scores
    )
    all_scores.to_csv(comp_dir / "combined_paired_test_scores.csv", index=False, encoding="utf-8-sig")

    protocol_summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": sid,
        "study_status": study_status,
        "pilot_warning": (
            "PILOT / EXPLORATORY STUDY: This test set (phase2_run_02, 3,107 frames across 25 videos) "
            "was previously inspected for error analysis. Final publication claims require an untouched "
            "holdout video/session split under a separate study_id."
        ) if study_status == "pilot" else "UNTOUCHED HOLDOUT STUDY",
        "phase2_run_id": loaded["phase2_run_id"],
        "unit_of_analysis": "annotated_frame",
        "test_splits": sorted(TEST_SPLITS),
        "required_split_match_method": "full_path",
        "required_preprocess_matches_phase2": True,
        "paired_complete_case": True,
        "bootstrap_unit": "video",
        "bootstrap_replicates": int(bootstrap_replicates),
        "bootstrap_seed": int(seed),
        "primary_anomaly_models": primary_models,
        "cv_baseline_models": cv_models if cv_scores_df is not None else [],
        "reference_model": "PaDiM",
        "n_videos": int(primary_boot["frame_metrics"]["n_videos"].iloc[0]),
        "n_frames": int(primary_boot["frame_metrics"]["n_frames"].iloc[0]),
        "n_positive": int(primary_boot["frame_metrics"]["n_positive"].iloc[0]),
        "n_negative": int(primary_boot["frame_metrics"]["n_negative"].iloc[0]),
        "provenance_hashes": loaded["provenance_hashes"],
        "model_artifacts": {
            m: {
                "artifact_dir": str(verified_bundles[m]["artifact_dir"]),
                "threshold": float(verified_bundles[m]["calibration"]["frame_threshold"]),
                "checkpoint_sha256": verified_bundles[m]["protocol"]["checkpoint_sha256"],
                "test_frame_scores_sha256": verified_bundles[m]["protocol"]["test_frame_scores_sha256"],
            }
            for m in primary_models
        },
        "library_versions": collect_library_versions(),
    }
    save_json_atomic(comp_dir / "comparison_protocol.json", protocol_summary)

    return {
        "tables": tables,
        "primary_scores": combined_primary_scores,
        "cv_scores": cv_scores_df,
        "all_scores": all_scores,
        "protocol_summary": protocol_summary,
        "comparison_dir": comp_dir,
    }
