"""Paired frame-level analysis of the Phase 3 benchmark output.

The video, not an individual frame, is the bootstrap resampling unit.
"""
from __future__ import annotations

import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)

from phase3_frame_benchmark import MODELS, TEST_SPLITS
from src.benchmark import CV_BASELINE_MODELS, PRIMARY_ANOMALY_MODELS
from src.benchmark.comparison import (
    build_provenance_summary_table,
    check_model_artifacts_status,
    compare_error_overlap_with_padim,
    load_and_verify_primary_models,
    load_cv_baseline_scores,
    run_multi_model_comparison,
)
from src.benchmark.metrics import (
    BOOTSTRAP_METRICS as BENCHMARK_BOOTSTRAP_METRICS,
    PRIMARY_METRICS as BENCHMARK_PRIMARY_METRICS,
    compute_frame_metrics,
    compute_model_metrics_tables,
    paired_cluster_bootstrap,
)

PRIMARY_METRICS = ('auprc', 'f1', 'balanced_accuracy', 'recall', 'specificity')
BOOTSTRAP_METRICS = PRIMARY_METRICS + ('auroc',)
KEY = ['video', 'frame_idx']


def frame_metrics(frame: pd.DataFrame) -> dict:
    y = frame['label'].to_numpy(dtype=int)
    pred = frame['pred'].to_numpy(dtype=int)
    score = frame['score'].to_numpy(dtype=float)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    two_classes = len(np.unique(y)) == 2
    return {
        'n_frames': int(len(frame)), 'n_positive': int((y == 1).sum()),
        'n_negative': int((y == 0).sum()), 'tn': int(tn), 'fp': int(fp),
        'fn': int(fn), 'tp': int(tp), 'prevalence': float((y == 1).mean()),
        'accuracy': float((pred == y).mean()),
        'balanced_accuracy': float(balanced_accuracy_score(y, pred)) if two_classes else np.nan,
        'precision': float(tp / (tp + fp)) if tp + fp else np.nan,
        'recall': float(tp / (tp + fn)) if tp + fn else np.nan,
        'specificity': float(tn / (tn + fp)) if tn + fp else np.nan,
        'f1': float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else np.nan,
        'auroc': float(roc_auc_score(y, score)) if two_classes else np.nan,
        'auprc': float(average_precision_score(y, score)) if two_classes else np.nan,
    }


def load_paired_test(output_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = Path(output_dir)
    scores = pd.read_csv(output/'frame_scores.csv')
    coverage = pd.read_csv(output/'coverage_by_video.csv')
    required = {'model', 'video', 'frame_idx', 'label', 'score', 'pred',
                'split', 'split_match_method', 'preprocess_matches_phase2', 'category'}
    if missing := required - set(scores):
        raise ValueError(f'Missing frame score columns: {sorted(missing)}')
    if scores.duplicated(['model', *KEY]).any():
        raise ValueError('Duplicate model/video/frame rows')
    if not np.isfinite(scores['score'].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite anomaly score')
    selected = scores[
        scores['split'].isin(TEST_SPLITS)
        & (scores['split_match_method'] == 'full_path')
        & (scores['preprocess_matches_phase2'] == True)
    ].copy()
    official_coverage = coverage[
        coverage['split'].isin(TEST_SPLITS)
        & (coverage['split_match_method'] == 'full_path')
        & (coverage['preprocess_matches_phase2'] == True)
        & (coverage['selected'] > 0)
    ].copy()
    if official_coverage.empty or selected.empty:
        raise ValueError('No fully matched held-out test frames')
    if (official_coverage['selected'] != official_coverage['scored']).any():
        bad = official_coverage.loc[official_coverage['selected'] != official_coverage['scored'], 'video'].tolist()
        raise ValueError(f'Incomplete held-out video coverage: {bad[:5]}')
    if set(selected['model']) != set(MODELS):
        raise ValueError(f'Expected models {MODELS}; found {sorted(selected.model.unique())}')
    reference = selected[selected.model == 'PaDiM'].set_index(KEY).sort_index()
    if len(reference) != int(official_coverage['selected'].sum()):
        raise ValueError('PaDiM frame count differs from selected held-out annotations')
    for model in MODELS:
        part = selected[selected.model == model].set_index(KEY).sort_index()
        if not part.index.equals(reference.index):
            raise ValueError(f'Paired frame keys differ for {model}')
        for col in ('label', 'split', 'category'):
            if not part[col].equals(reference[col]):
                raise ValueError(f'Paired {col} differs for {model}')
    if reference.label.nunique() != 2:
        raise ValueError('Held-out frame set needs both normal and anomaly labels')
    return selected, official_coverage


def analyse(output_dir: str | Path, bootstrap_replicates: int = 1000,
            seed: int = 2026) -> dict[str, pd.DataFrame]:
    """Write complete-case frame metrics and paired video-cluster bootstrap CIs."""
    if bootstrap_replicates < 100:
        raise ValueError('Use at least 100 video bootstrap replicates')
    output = Path(output_dir)
    scores, coverage = load_paired_test(output)
    rng = np.random.default_rng(seed)
    videos = sorted(scores.video.unique())
    if len(videos) < 2:
        raise ValueError('Cluster bootstrap needs at least two held-out videos')
    by_model = {model: scores[scores.model == model].copy() for model in MODELS}
    frame_table = pd.DataFrame([
        {'model': model, 'n_videos': len(videos), **frame_metrics(part)}
        for model, part in by_model.items()
    ])
    category_table = pd.DataFrame([
        {'model': model, 'category': category, 'n_videos': part.video.nunique(), **frame_metrics(part)}
        for model, model_part in by_model.items()
        for category, part in model_part.groupby('category')
    ])
    video_table = pd.DataFrame([
        {'model': model, 'video': video, 'category': part.category.iloc[0], **frame_metrics(part)}
        for model, model_part in by_model.items()
        for video, part in model_part.groupby('video')
    ])
    groups = {model: [part[part.video == video] for video in videos]
              for model, part in by_model.items()}
    draws = {model: {metric: [] for metric in BOOTSTRAP_METRICS} for model in MODELS}
    deltas = {model: {metric: [] for metric in BOOTSTRAP_METRICS}
              for model in MODELS if model != 'PaDiM'}
    for _ in range(bootstrap_replicates):
        sampled = rng.integers(0, len(videos), len(videos))
        current = {}
        for model in MODELS:
            sample = pd.concat([groups[model][i] for i in sampled], ignore_index=True)
            current[model] = frame_metrics(sample)
            for metric in BOOTSTRAP_METRICS:
                draws[model][metric].append(current[model][metric])
        for model in deltas:
            for metric in BOOTSTRAP_METRICS:
                deltas[model][metric].append(current['PaDiM'][metric] - current[model][metric])

    def interval(values: list[float]) -> tuple[float, float, int]:
        valid = np.asarray(values, dtype=float)
        valid = valid[np.isfinite(valid)]
        if len(valid) < bootstrap_replicates * .95:
            return np.nan, np.nan, len(valid)
        low, high = np.quantile(valid, [.025, .975])
        return float(low), float(high), len(valid)

    ci_rows, delta_rows = [], []
    for model in MODELS:
        point = frame_table.set_index('model').loc[model]
        for metric in BOOTSTRAP_METRICS:
            low, high, n_valid = interval(draws[model][metric])
            ci_rows.append({'model': model, 'metric': metric, 'estimate': point[metric],
                            'ci95_low': low, 'ci95_high': high, 'valid_replicates': n_valid})
    for model in deltas:
        point_model = frame_table.set_index('model').loc[model]
        point_padim = frame_table.set_index('model').loc['PaDiM']
        for metric in BOOTSTRAP_METRICS:
            low, high, n_valid = interval(deltas[model][metric])
            delta_rows.append({'comparison': f'PaDiM - {model}', 'metric': metric,
                               'estimate': point_padim[metric] - point_model[metric],
                               'ci95_low': low, 'ci95_high': high,
                               'valid_replicates': n_valid})
    tables = {'frame_metrics': frame_table, 'cluster_ci': pd.DataFrame(ci_rows),
              'paired_differences': pd.DataFrame(delta_rows),
              'by_category': category_table, 'by_video_diagnostic': video_table,
              'test_coverage': coverage}
    for name, table in tables.items():
        table.to_csv(output/f'comparison_{name}.csv', index=False, encoding='utf-8-sig')
    def package_version(name: str) -> str | None:
        try:
            return version(name)
        except PackageNotFoundError:
            return None

    run_summary = output/'summary.json'
    source_summary = json.loads(run_summary.read_text(encoding='utf-8')) if run_summary.is_file() else {}
    (output/'comparison_protocol.json').write_text(json.dumps({
        'unit_of_analysis': 'annotated frame', 'test_split': sorted(TEST_SPLITS),
        'required_split_match': 'full_path', 'required_phase2_preprocess_match': True,
        'paired_complete_case': True, 'bootstrap_unit': 'video',
        'bootstrap_replicates': bootstrap_replicates, 'seed': seed,
        'threshold_policy': 'PaDiM/CV Reference: locked Phase 2 validation; CV Gradient/DoG: normal validation frames only',
        'models': list(MODELS), 'n_videos': len(videos),
        'n_frames': int(frame_table.n_frames.iloc[0]),
        'run_id': source_summary.get('run_id'),
        'thresholds': source_summary.get('thresholds'),
        'primary_pooling': source_summary.get('primary_pooling'),
        'padim_feature_device': source_summary.get('padim_feature_device'),
        'cv_ablation_calibration': source_summary.get('cv_ablation_calibration'),
        'frame_scores_sha256': hashlib.sha256((output/'frame_scores.csv').read_bytes()).hexdigest(),
        'library_versions': {name: package_version(name) for name in
                             ('numpy', 'pandas', 'scikit-learn', 'torch', 'torchvision', 'opencv-python')},
    }, ensure_ascii=False, indent=2), encoding='utf-8')
    return tables
