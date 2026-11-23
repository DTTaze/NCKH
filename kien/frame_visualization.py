"""Inspect benchmark decisions on the exact annotated source frames."""
from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from phase3_frame_benchmark import (
    BottleSegmenter,
    annotation_data,
    build_temporal_median_background,
    norm,
    reconstruct_roi,
)
from src.benchmark import PRIMARY_ANOMALY_MODELS
from src.benchmark.data import (
    _video_cache_dir,
    get_model_artifact_dir,
    get_phase2_run_dir,
    load_benchmark_config,
    load_phase2_config,
    load_phase2_dataset_bundle,
)
from src.phase1.roi import ROIReader
from src.phase2.manifest import load_manifest_jsonl

CASES = {
    "TP": (1, 1),
    "TN": (0, 0),
    "FP": (0, 1),
    "FN": (1, 0),
}


def select_examples(
    scores: pd.DataFrame,
    model: str = "PaDiM",
    case: str = "FN",
    count: int = 6,
    seed: int = 2026,
) -> pd.DataFrame:
    """Sample different videos and categories before taking a second frame."""
    if case not in CASES:
        raise ValueError(f"case must be one of {tuple(CASES)}")
    if count < 1:
        raise ValueError("count must be positive")
    label, pred = CASES[case]
    pool = scores[(scores.model == model) & (scores.label == label) & (scores.pred == pred)]
    if pool.empty:
        raise ValueError(f"No {case} frames for {model}")
    rng = np.random.default_rng(seed)
    buckets = deque()
    for _, category in pool.groupby("category", sort=True):
        per_video = []
        for _, video in category.groupby("video", sort=True):
            per_video.append(video.iloc[int(rng.integers(len(video)))])
        rng.shuffle(per_video)
        buckets.append(deque(per_video))
    chosen = []
    while buckets and len(chosen) < count:
        bucket = buckets.popleft()
        chosen.append(bucket.popleft())
        if bucket:
            buckets.append(bucket)
    if len(chosen) < count:
        used = {(row.video, int(row.frame_idx)) for row in chosen}
        remaining = pool[
            [
                (video, int(idx)) not in used
                for video, idx in zip(pool.video, pool.frame_idx)
            ]
        ]
        if not remaining.empty:
            extra = remaining.iloc[rng.permutation(len(remaining))[: count - len(chosen)]]
            chosen.extend(row for _, row in extra.iterrows())
    return pd.DataFrame(chosen).reset_index(drop=True)


def _decode_frame(video_path: Path, frame_idx: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frame = None
    try:
        for _ in range(frame_idx + 1):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {frame_idx}: {video_path}")
    finally:
        capture.release()
    return frame


def _load_or_reconstruct_roi(
    project: Path,
    doc: Dict[str, Any],
    frame: np.ndarray,
    idx: int,
    backgrounds: Dict[Path, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    cfg_bench = load_benchmark_config(project)
    cfg2 = load_phase2_config(project, cfg_bench)
    if (cfg2.get('dataset') or {}).get('backend') == 'metadata':
        run_dir = get_phase2_run_dir(project, cfg_bench)
        manifest = run_dir / 'dataset' / 'manifest.jsonl'
        matches = [record for record in load_manifest_jsonl(manifest)
                   if norm(record['video_relpath']) == norm(doc['rel'])
                   and int(record['frame_idx']) == int(idx)]
        if len(matches) != 1:
            raise ValueError(f"Expected one ROI metadata record for {doc['rel']} frame {idx}; found {len(matches)}")
        height, width = cfg_bench.get('protocol', {}).get('input_size', [512, 256])
        with ROIReader() as reader:
            loaded = reader.get_roi(matches[0], run_dir / 'dataset', (width, height), frame=frame)
        return loaded['image'], loaded['mask']
    try:
        run_dir = get_phase2_run_dir(project, cfg_bench)
        prep_hash = str(load_phase2_dataset_bundle(run_dir)["provenance_hashes"].get("preprocessing_hash", ""))
        cache_root = project / cfg_bench.get("paths", {}).get("roi_cache_dir", "cache/benchmark_test_rois")
        v_dir = _video_cache_dir(cache_root, doc, prep_hash)
        npz_path = v_dir / f"frame_{int(idx):06d}.npz"
        if npz_path.is_file():
            with np.load(str(npz_path)) as data:
                return data["roi"], data["mask"]
    except Exception:
        pass

    cfg = doc["cfg"]
    source = doc["source"]
    if cfg.segmentation_mode == "temporal_median":
        if source not in backgrounds:
            backgrounds[source] = build_temporal_median_background(source, cfg)
        background = backgrounds[source]
    else:
        background = None
    segmenter = BottleSegmenter(background, cfg)
    roi, mask, _ = reconstruct_roi(frame, doc["selected"][idx], cfg, segmenter)
    return roi, mask


def _load_detector_for_heatmap(
    project: Path,
    model: str,
    device: str = "cpu",
    run_id: Optional[str] = None,
    study_id: Optional[str] = None,
) -> Any:
    cfg = yaml.safe_load((project / "configs" / "phase2_baselines.yaml").read_text(encoding="utf-8"))
    selected_run = run_id or cfg["run_id"]

    if model == "PaDiM":
        from src.phase2.padim_adapter import MaskAwarePaDiM
        detector = MaskAwarePaDiM(device=device)
        detector.load(project / "output" / "phase2_baselines" / selected_run / "artifacts" / "padim_stats.pt")
        return detector
    if model in ("CV_Reference", "CV_Gradient", "CV_DoG"):
        from src.phase2.cv_reference import CVReferenceModel
        detector = CVReferenceModel()
        detector.load(project / "output" / "phase2_baselines" / selected_run / "artifacts" / "cv_reference.npz")
        return detector

    cfg_bench = load_benchmark_config(project)
    sid = study_id or cfg_bench.get("study_id", "pilot_phase2_run_02")

    if model == "PatchCore":
        from src.models.patchcore.adapter import MaskAwarePatchCore
        art_dir = get_model_artifact_dir(project, cfg_bench, "patchcore", study_id=sid)
        detector = MaskAwarePatchCore(device=device)
        detector.load(art_dir / "checkpoint" / "patchcore_memory_bank.pt")
        return detector
    if model == "EfficientAD":
        from src.models.efficientad.adapter import MaskAwareEfficientAD
        art_dir = get_model_artifact_dir(project, cfg_bench, "efficientad", study_id=sid)
        detector = MaskAwareEfficientAD(device=device)
        detector.load(art_dir / "checkpoint" / "efficientad_weights.pt")
        return detector
    if model == "Reverse_Distillation":
        from src.models.reverse_distillation.adapter import MaskAwareReverseDistillation
        art_dir = get_model_artifact_dir(project, cfg_bench, "reverse_distillation", study_id=sid)
        detector = MaskAwareReverseDistillation(device=device)
        detector.load(art_dir / "checkpoint" / "reverse_distillation_weights.pt")
        return detector

    raise ValueError(f"No heatmap implementation for {model}")


def show_examples(
    scores: pd.DataFrame,
    project_dir: str | Path,
    model: str = "PaDiM",
    case: str = "FN",
    count: int = 6,
    seed: int = 2026,
    show_heatmap: bool = False,
    padim_device: str = "cpu",
    run_id: str | None = None,
    study_id: str | None = None,
    save_path: str | Path | None = None,
):
    """Show source frame and canonical liquid ROI; optionally recompute a heatmap."""
    project = Path(project_dir).resolve()
    examples = select_examples(scores, model, case, count, seed)
    data_dir = project / "data"
    if not data_dir.is_dir():
        data_dir = project / "dataset"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"MOV .* mtime đổi")
        docs, _ = annotation_data(project / "annotations", data_dir)

    detector = None
    if show_heatmap:
        detector = _load_detector_for_heatmap(
            project,
            model=model,
            device=padim_device or "cpu",
            run_id=run_id,
            study_id=study_id,
        )

    ncols = 3 if show_heatmap else 2
    fig, axes = plt.subplots(len(examples), ncols, figsize=(14, 3.5 * len(examples)), squeeze=False)
    backgrounds = {}
    for i, row in examples.iterrows():
        doc = docs[norm(row.video)]
        idx = int(row.frame_idx)
        source = doc["source"]
        frame = _decode_frame(source, idx)
        roi, mask = _load_or_reconstruct_roi(project, doc, frame, idx, backgrounds)
        axes[i, 0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        axes[i, 0].set_title(f"{row.video} · frame {idx}")
        axes[i, 1].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        axes[i, 1].set_title(f"{model} {case}: score {row.score:.3f} / ngưỡng {row.threshold:.3f}")
        if show_heatmap and detector is not None:
            result = detector.predict(roi, mask)
            cue = {
                "PaDiM": "anomaly_map",
                "PatchCore": "anomaly_map",
                "EfficientAD": "anomaly_map",
                "Reverse_Distillation": "anomaly_map",
                "CV_Reference": "anomaly_map",
                "CV_Gradient": "gradient_residual",
                "CV_DoG": "dog_residual",
            }[model]
            anomaly_map = result[cue]
            valid = result["inspectable_mask"] > 0
            heat = np.ma.masked_where(~valid, anomaly_map)
            axes[i, 2].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            axes[i, 2].imshow(heat, cmap="inferno", alpha=0.65)
            axes[i, 2].set_title("Bản đồ điểm dị thường trên ROI (minh họa)")
        for ax in axes[i]:
            ax.axis("off")
    fig.tight_layout()
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=120, bbox_inches="tight")
    return fig, examples


def show_paired_model_comparison_gallery(
    combined_scores: pd.DataFrame,
    project_dir: str | Path,
    models: Sequence[str] = PRIMARY_ANOMALY_MODELS,
    mode: str = "padim_fn_recovered",
    count: int = 4,
    seed: int = 2026,
    show_heatmap: bool = True,
    device: str = "cpu",
    study_id: Optional[str] = None,
    save_path: Optional[str | Path] = None,
):
    """
    Displays a paired frame comparison across all 4 primary anomaly models on the
    exact same `(video, frame_idx)` key.

    `mode`:
      - `"padim_fn_recovered"`: anomaly frames where PaDiM missed (FN) and >=1 new model detected (TP)
      - `"all_fn"`: anomaly frames missed by all models
      - `"any_fp"`: normal frames where >=1 model had a false alarm (FP)
    """
    project = Path(project_dir).resolve()
    models = list(models)
    piv_pred = combined_scores.pivot(
        index=["video", "frame_idx", "category", "label"],
        columns="model",
        values="pred",
    )
    piv_score = combined_scores.pivot(
        index=["video", "frame_idx", "category", "label"],
        columns="model",
        values="score",
    )
    piv_thresh = combined_scores.pivot(
        index=["video", "frame_idx", "category", "label"],
        columns="model",
        values="threshold",
    )

    labels = piv_pred.index.get_level_values("label").to_numpy(dtype=int)
    new_models = [m for m in models if m != "PaDiM"]

    if mode == "padim_fn_recovered":
        cond = (labels == 1) & (piv_pred["PaDiM"] == 0) & (piv_pred[new_models].sum(axis=1) > 0)
    elif mode == "all_fn":
        cond = (labels == 1) & (piv_pred[models].sum(axis=1) == 0)
    elif mode == "any_fp":
        cond = (labels == 0) & (piv_pred[models].sum(axis=1) > 0)
    else:
        cond = labels == 1

    candidates = piv_pred[cond]
    if candidates.empty:
        candidates = piv_pred[labels == 1]

    rng = np.random.default_rng(seed)
    # Diversify across videos
    chosen_keys = []
    by_vid = {}
    for idx_tuple in candidates.index:
        by_vid.setdefault(idx_tuple[0], []).append(idx_tuple)
    for vid in sorted(by_vid.keys()):
        opts = by_vid[vid]
        chosen_keys.append(opts[int(rng.integers(len(opts)))])
        if len(chosen_keys) >= count:
            break
    if len(chosen_keys) < count:
        for idx_tuple in candidates.index:
            if idx_tuple not in chosen_keys:
                chosen_keys.append(idx_tuple)
            if len(chosen_keys) >= count:
                break

    data_dir = project / "data" if (project / "data").is_dir() else project / "dataset"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"MOV .* mtime đổi")
        docs, _ = annotation_data(project / "annotations", data_dir)

    detectors = {}
    if show_heatmap:
        for m in models:
            detectors[m] = _load_detector_for_heatmap(project, m, device=device, study_id=study_id)

    ncols = 1 + len(models)
    fig, axes = plt.subplots(
        len(chosen_keys),
        ncols,
        figsize=(3.4 * ncols, 3.8 * len(chosen_keys)),
        squeeze=False,
    )
    backgrounds = {}
    summary_rows = []

    for r_i, key_tuple in enumerate(chosen_keys):
        video, f_idx, category, label = key_tuple
        f_idx = int(f_idx)
        doc = docs[norm(video)]
        source = doc["source"]
        frame = _decode_frame(source, f_idx)
        roi, mask = _load_or_reconstruct_roi(project, doc, frame, f_idx, backgrounds)

        axes[r_i, 0].imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
        axes[r_i, 0].set_title(f"{video}\nframe {f_idx} (label={label})", fontsize=9)
        axes[r_i, 0].axis("off")

        row_info = {"video": video, "frame_idx": f_idx, "category": category, "label": int(label)}
        for m_i, m in enumerate(models, start=1):
            ax = axes[r_i, m_i]
            sc = float(piv_score.loc[key_tuple, m])
            th = float(piv_thresh.loc[key_tuple, m])
            pr = int(piv_pred.loc[key_tuple, m])
            decision_tag = "TP" if (label == 1 and pr == 1) else ("FN" if (label == 1 and pr == 0) else ("FP" if (label == 0 and pr == 1) else "TN"))
            row_info[f"{m}_score"] = round(sc, 4)
            row_info[f"{m}_threshold"] = round(th, 4)
            row_info[f"{m}_case"] = decision_tag

            ax.imshow(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            if show_heatmap and m in detectors:
                res = detectors[m].predict(roi, mask)
                valid = res["inspectable_mask"] > 0
                heat = np.ma.masked_where(~valid, res["anomaly_map"])
                ax.imshow(heat, cmap="inferno", alpha=0.65)
            ax.set_title(f"{m} [{decision_tag}]\n{sc:.3f} / th={th:.3f}", fontsize=9)
            ax.axis("off")
        summary_rows.append(row_info)

    fig.tight_layout()
    if save_path is not None:
        target = Path(save_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=120, bbox_inches="tight")
    return fig, pd.DataFrame(summary_rows)
