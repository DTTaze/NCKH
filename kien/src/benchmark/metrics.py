"""
Unified frame-level anomaly detection metrics and paired video-cluster bootstrap
confidence intervals (`src.benchmark.metrics`).

Used identically by single-model notebooks (05–07) and the multi-model
comparison notebook (04).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

PRIMARY_METRICS = (
    "auprc",
    "auroc",
    "f1",
    "balanced_accuracy",
    "recall",
    "specificity",
    "precision",
    "fp_per_1000_normal",
)

BOOTSTRAP_METRICS = (
    "auprc",
    "f1",
    "balanced_accuracy",
    "recall",
    "specificity",
    "auroc",
)


def compute_frame_metrics(frame_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Computes frame-level classification and ranking metrics directly from the
    confusion matrix and continuous anomaly scores.

    When a class is absent (e.g. a single normal video or a single anomaly category),
    metrics that require the missing class are set to `np.nan` (never coerced to 0)
    along with an explicit `undefined_reason`.
    """
    n_frames = int(len(frame_df))
    n_videos = int(frame_df["video"].nunique()) if ("video" in frame_df.columns and not frame_df.empty) else 0

    if frame_df.empty:
        return {
            "n_videos": 0,
            "n_frames": 0,
            "n_positive": 0,
            "n_negative": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "prevalence": np.nan,
            "recall": np.nan,
            "recall_at_locked_threshold": np.nan,
            "specificity": np.nan,
            "false_alarm_rate_locked": np.nan,
            "fp_per_1000_normal": np.nan,
            "precision": np.nan,
            "f1": np.nan,
            "balanced_accuracy": np.nan,
            "accuracy": np.nan,
            "auroc": np.nan,
            "auprc": np.nan,
            "recall_at_spec_99": np.nan,
            "recall_at_spec_985": np.nan,
            "undefined_reason": "empty_subset",
        }

    y = frame_df["label"].to_numpy(dtype=int)
    pred = frame_df["pred"].to_numpy(dtype=int)
    score = frame_df["score"].to_numpy(dtype=float)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)
    n_pos = tp + fn
    n_neg = tn + fp
    has_pos = n_pos > 0
    has_neg = n_neg > 0
    two_classes = has_pos and has_neg

    undefined_reasons: List[str] = []
    if not has_pos:
        undefined_reasons.append("no_positive_frames")
    if not has_neg:
        undefined_reasons.append("no_negative_frames")
    if has_pos and (tp + fp) == 0:
        undefined_reasons.append("zero_predicted_positives_precision_undefined")

    recall = float(tp / n_pos) if has_pos else np.nan
    specificity = float(tn / n_neg) if has_neg else np.nan
    false_alarm_rate = float(fp / n_neg) if has_neg else np.nan
    fp_per_1000 = float(1000.0 * fp / n_neg) if has_neg else np.nan
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else np.nan
    f1 = float(2 * tp / (2 * tp + fp + fn)) if (has_pos and (2 * tp + fp + fn) > 0) else np.nan
    balanced_acc = float(0.5 * (recall + specificity)) if two_classes else np.nan
    accuracy = float((tp + tn) / n_frames)
    prevalence = float(n_pos / n_frames)

    auroc = float(roc_auc_score(y, score)) if two_classes else np.nan
    auprc = float(average_precision_score(y, score)) if two_classes else np.nan

    if two_classes:
        neg_scores = score[y == 0]
        pos_scores = score[y == 1]
        th_spec99 = float(np.quantile(neg_scores, 0.99))
        th_spec985 = float(np.quantile(neg_scores, 1.0 - (17.0 / 1176.0)))
        recall_at_spec_99 = float(np.mean(pos_scores >= th_spec99))
        recall_at_spec_985 = float(np.mean(pos_scores >= th_spec985))
    else:
        recall_at_spec_99 = np.nan
        recall_at_spec_985 = np.nan

    return {
        "n_videos": n_videos,
        "n_frames": n_frames,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "prevalence": prevalence,
        "recall": recall,
        "recall_at_locked_threshold": recall,
        "specificity": specificity,
        "false_alarm_rate_locked": false_alarm_rate,
        "fp_per_1000_normal": fp_per_1000,
        "precision": precision,
        "f1": f1,
        "balanced_accuracy": balanced_acc,
        "accuracy": accuracy,
        "auroc": auroc,
        "auprc": auprc,
        "recall_at_spec_99": recall_at_spec_99,
        "recall_at_spec_985": recall_at_spec_985,
        "undefined_reason": ";".join(undefined_reasons) if undefined_reasons else None,
    }


def compute_model_metrics_tables(
    scores_df: pd.DataFrame,
    models: Optional[Sequence[str]] = None,
    study_status: str = "pilot",
) -> Dict[str, pd.DataFrame]:
    """
    Computes main frame-level table, per-category breakdown, and per-video diagnostic
    breakdown for one or more models in `scores_df`.
    """
    if models is None:
        models = list(dict.fromkeys(scores_df["model"].astype(str).tolist()))

    frame_rows: List[Dict[str, Any]] = []
    category_rows: List[Dict[str, Any]] = []
    video_rows: List[Dict[str, Any]] = []

    for model in models:
        m_df = scores_df[scores_df["model"] == model]
        if m_df.empty:
            continue
        thresh = float(m_df["threshold"].iloc[0]) if "threshold" in m_df.columns else np.nan
        mean_lat = float(m_df["latency_ms"].dropna().mean()) if ("latency_ms" in m_df.columns and m_df["latency_ms"].notna().any()) else np.nan

        frame_rows.append({
            "study_status": study_status,
            "model": model,
            "threshold": thresh,
            **compute_frame_metrics(m_df),
            "mean_latency_ms": mean_lat,
        })

        for cat, c_part in m_df.groupby("category", sort=True):
            category_rows.append({
                "study_status": study_status,
                "model": model,
                "category": str(cat),
                **compute_frame_metrics(c_part),
            })

        for vid, v_part in m_df.groupby("video", sort=True):
            video_rows.append({
                "study_status": study_status,
                "model": model,
                "video": str(vid),
                "category": str(v_part["category"].iloc[0]),
                "split": str(v_part["split"].iloc[0]) if "split" in v_part.columns else "",
                **compute_frame_metrics(v_part),
            })

    return {
        "frame_metrics": pd.DataFrame(frame_rows),
        "by_category": pd.DataFrame(category_rows),
        "by_video_diagnostic": pd.DataFrame(video_rows),
    }


def paired_cluster_bootstrap(
    scores_df: pd.DataFrame,
    models: Sequence[str],
    reference_model: str = "PaDiM",
    bootstrap_replicates: int = 1000,
    seed: int = 2026,
    cluster_col: str = "video",
    study_status: str = "pilot",
) -> Dict[str, pd.DataFrame]:
    """
    Computes 95% percentile bootstrap confidence intervals and paired differences
    relative to `reference_model` (`PaDiM`) using whole videos (or session groups)
    as the resampling unit.

    In every bootstrap replicate, the exact same resampled video clusters are
    evaluated across all models.
    """
    if bootstrap_replicates < 100:
        raise ValueError("bootstrap_replicates must be at least 100")

    models = list(models)
    if reference_model not in models:
        raise ValueError(f"reference_model {reference_model!r} must be included in models {models}")

    if cluster_col not in scores_df.columns:
        raise ValueError(f"Cluster column {cluster_col!r} not found in scores_df")

    clusters = sorted(scores_df[cluster_col].astype(str).unique().tolist())
    n_clusters = len(clusters)
    if n_clusters < 2:
        raise ValueError(f"Cluster bootstrap requires at least 2 clusters, found {n_clusters}")

    by_model = {m: scores_df[scores_df["model"] == m].copy() for m in models}
    point_tables = compute_model_metrics_tables(scores_df, models=models, study_status=study_status)
    frame_table = point_tables["frame_metrics"]
    point_lookup = frame_table.set_index("model")

    # Pre-slice each model's DataFrame by cluster for fast intact-cluster resampling
    groups_by_model: Dict[str, List[pd.DataFrame]] = {
        m: [part[part[cluster_col].astype(str) == c] for c in clusters]
        for m, part in by_model.items()
    }

    draws: Dict[str, Dict[str, List[float]]] = {
        m: {metric: [] for metric in BOOTSTRAP_METRICS} for m in models
    }
    # Store both `PaDiM - model` (compatible with existing frame_model_comparison.py)
    # and `model - PaDiM`
    deltas_padim_minus_model: Dict[str, Dict[str, List[float]]] = {
        m: {metric: [] for metric in BOOTSTRAP_METRICS}
        for m in models
        if m != reference_model
    }
    deltas_model_minus_padim: Dict[str, Dict[str, List[float]]] = {
        m: {metric: [] for metric in BOOTSTRAP_METRICS}
        for m in models
        if m != reference_model
    }

    rng = np.random.default_rng(int(seed))
    for _ in range(int(bootstrap_replicates)):
        sampled_idx = rng.integers(0, n_clusters, n_clusters)
        current: Dict[str, Dict[str, Any]] = {}
        for m in models:
            sample_df = pd.concat([groups_by_model[m][i] for i in sampled_idx], ignore_index=True)
            current[m] = compute_frame_metrics(sample_df)
            for metric in BOOTSTRAP_METRICS:
                draws[m][metric].append(float(current[m][metric]))

        for m in deltas_padim_minus_model:
            for metric in BOOTSTRAP_METRICS:
                ref_val = float(current[reference_model][metric])
                mod_val = float(current[m][metric])
                deltas_padim_minus_model[m][metric].append(ref_val - mod_val)
                deltas_model_minus_padim[m][metric].append(mod_val - ref_val)

    def _percentile_ci(values: List[float]) -> Tuple[float, float, int]:
        arr = np.asarray(values, dtype=float)
        valid = arr[np.isfinite(arr)]
        if len(valid) < bootstrap_replicates * 0.95:
            return np.nan, np.nan, int(len(valid))
        low, high = np.quantile(valid, [0.025, 0.975])
        return float(low), float(high), int(len(valid))

    ci_rows: List[Dict[str, Any]] = []
    for m in models:
        pt = point_lookup.loc[m]
        for metric in BOOTSTRAP_METRICS:
            low, high, n_valid = _percentile_ci(draws[m][metric])
            ci_rows.append({
                "study_status": study_status,
                "model": m,
                "metric": metric,
                "estimate": float(pt[metric]),
                "ci95_low": low,
                "ci95_high": high,
                "n_clusters": n_clusters,
                "bootstrap_unit": cluster_col,
                "valid_replicates": n_valid,
            })

    delta_rows: List[Dict[str, Any]] = []
    for m in deltas_padim_minus_model:
        pt_mod = point_lookup.loc[m]
        pt_ref = point_lookup.loc[reference_model]
        for metric in BOOTSTRAP_METRICS:
            low_pm, high_pm, n_valid = _percentile_ci(deltas_padim_minus_model[m][metric])
            low_mp, high_mp, _ = _percentile_ci(deltas_model_minus_padim[m][metric])
            est_pm = float(pt_ref[metric] - pt_mod[metric])
            est_mp = float(pt_mod[metric] - pt_ref[metric])
            delta_rows.append({
                "study_status": study_status,
                "comparison": f"{reference_model} - {m}",
                "model": m,
                "reference_model": reference_model,
                "metric": metric,
                "estimate": est_pm,
                "ci95_low": low_pm,
                "ci95_high": high_pm,
                "delta_model_minus_ref": est_mp,
                "delta_model_minus_ref_ci95_low": low_mp,
                "delta_model_minus_ref_ci95_high": high_mp,
                "n_clusters": n_clusters,
                "bootstrap_unit": cluster_col,
                "valid_replicates": n_valid,
            })

    return {
        "frame_metrics": frame_table,
        "cluster_ci": pd.DataFrame(ci_rows),
        "paired_differences": pd.DataFrame(delta_rows),
        "by_category": point_tables["by_category"],
        "by_video_diagnostic": point_tables["by_video_diagnostic"],
    }
