"""
Shared data loading, ROI reconstruction, and anti-leakage split helpers for the
frame-level anomaly benchmark (`src.benchmark.data`).
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from annotate_frames import (
    BottleSegmenter,
    build_temporal_median_background,
)
from phase3_frame_benchmark import (
    EXPLORATORY_SPLITS,
    TEST_SPLITS,
    TRAIN_SPLITS,
    annotation_data,
    determine_split,
    inspect_phase1_consistency,
    manifest_splits,
    norm,
    reconstruct_roi,
)
from src.phase2.manifest import (
    enforce_train_normal_only,
    enforce_val_calibration_only,
    load_manifest_jsonl,
    validate_group_disjointness,
)
from src.phase2.dataset import SampleLoader
from src.phase1.roi import ROIReader
from src.phase2.provenance import (
    compute_dict_hash,
    compute_sha256_bytes,
    compute_sha256_file,
    load_run_metadata,
)


def normalize_relpath(relpath: str) -> str:
    """Normalizes a relative video path to canonical NFC lowercase forward-slash form."""
    return norm(relpath)


def make_frame_key(video_relpath: str, frame_idx: int) -> Tuple[str, int]:
    """Creates canonical frame key `(normalized_video_relpath, int(frame_idx))`."""
    idx = int(frame_idx)
    if idx < 0:
        raise ValueError(f"frame_idx must be non-negative, got {idx}")
    v = normalize_relpath(video_relpath)
    if not v:
        raise ValueError("video_relpath cannot be empty")
    return (v, idx)


def find_project_dir(start: Optional[Path] = None) -> Path:
    """Finds the `NCKH/kien` project directory from any working directory."""
    cwd = (Path(start) if start is not None else Path.cwd()).resolve()
    candidates = [cwd, *cwd.parents, cwd / "kien", cwd / "NCKH" / "kien"]
    for p in candidates:
        if (p / "phase3_frame_benchmark.py").is_file() and (p / "configs" / "phase2_baselines.yaml").is_file():
            return p.resolve()
    raise FileNotFoundError(f"Could not locate NCKH/kien project root starting from {cwd}")


def load_benchmark_config(
    project_dir: Path,
    config_relpath: str | Path = "configs/frame_anomaly_models.yaml",
) -> Dict[str, Any]:
    """Loads `configs/frame_anomaly_models.yaml`."""
    project_dir = Path(project_dir).resolve()
    cfg_path = Path(config_relpath)
    if not cfg_path.is_absolute():
        cfg_path = project_dir / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Benchmark config not found: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


def load_phase2_config(
    project_dir: Path,
    cfg_bench: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Loads `configs/phase2_baselines.yaml`."""
    project_dir = Path(project_dir).resolve()
    rel = (cfg_bench or {}).get("phase2_config_path", "configs/phase2_baselines.yaml")
    cfg_path = Path(rel)
    if not cfg_path.is_absolute():
        cfg_path = project_dir / cfg_path
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Phase 2 config not found: {cfg_path}")
    return yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}


def get_phase2_run_dir(
    project_dir: Path,
    cfg_bench: Dict[str, Any],
    phase2_run_id: Optional[str] = None,
) -> Path:
    """Returns `output/phase2_baselines/<phase2_run_id>`."""
    project_dir = Path(project_dir).resolve()
    run_id = str(phase2_run_id or cfg_bench.get("phase2_run_id", "phase2_run_02"))
    base = Path(cfg_bench.get("paths", {}).get("phase2_output_base_dir", "output/phase2_baselines"))
    if not base.is_absolute():
        base = project_dir / base
    return (base / run_id).resolve()


def get_model_artifact_dir(
    project_dir: Path,
    cfg_bench: Dict[str, Any],
    model_key: str,
    study_id: Optional[str] = None,
    model_run_id: Optional[str] = None,
) -> Path:
    """
    Returns `output/model_benchmark/<study_id>/<model_folder>/<model_run_id>`.
    """
    project_dir = Path(project_dir).resolve()
    sid = str(study_id or cfg_bench.get("study_id", "pilot_phase2_run_02"))
    models_cfg = cfg_bench.get("models", {})
    m_cfg = models_cfg.get(model_key)
    if m_cfg is None:
        # Try matching by model_name
        for k, v in models_cfg.items():
            if v.get("model_name") == model_key or k == model_key.lower():
                m_cfg = v
                break
    if m_cfg is None:
        raise KeyError(f"Unknown model key in benchmark config: {model_key}")
    folder = str(m_cfg.get("folder_name", model_key.lower()))
    m_run_id = str(model_run_id or m_cfg.get("model_run_id", f"{folder}_run_01"))
    base = Path(cfg_bench.get("paths", {}).get("benchmark_output_base_dir", "output/model_benchmark"))
    if not base.is_absolute():
        base = project_dir / base
    return (base / sid / folder / m_run_id).resolve()


def get_comparison_dir(
    project_dir: Path,
    cfg_bench: Dict[str, Any],
    study_id: Optional[str] = None,
) -> Path:
    """Returns `output/model_benchmark/<study_id>/comparison`."""
    project_dir = Path(project_dir).resolve()
    sid = str(study_id or cfg_bench.get("study_id", "pilot_phase2_run_02"))
    base = Path(cfg_bench.get("paths", {}).get("benchmark_output_base_dir", "output/model_benchmark"))
    if not base.is_absolute():
        base = project_dir / base
    return (base / sid / "comparison").resolve()


def load_phase2_dataset_bundle(
    run_dir: Path,
    cfg2: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Loads and validates the Phase 2 manifest, splits, train_samples, and run_metadata.
    Verifies group disjointness and hash consistency.
    """
    run_dir = Path(run_dir).resolve()
    dataset_dir = run_dir / "dataset"
    manifest_path = dataset_dir / "manifest.jsonl"
    splits_path = dataset_dir / "splits.json"
    train_samples_path = dataset_dir / "train_samples.json"
    run_meta_path = run_dir / "run_metadata.json"

    for req in (manifest_path, splits_path, run_meta_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Phase 2 dataset file: {req}")

    records = load_manifest_jsonl(manifest_path)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    run_meta = load_run_metadata(run_meta_path)

    # Verify group/video disjointness across splits
    validate_group_disjointness(splits, records)

    if train_samples_path.is_file():
        train_samples_doc = json.loads(train_samples_path.read_text(encoding="utf-8"))
        selected_train_ids = list(train_samples_doc.get("selected_sample_ids", []))
    else:
        selected_train_ids = sorted(r["sample_id"] for r in records if r.get("split") == "train_normal")

    manifest_hash = compute_sha256_file(manifest_path)
    splits_hash = compute_sha256_file(splits_path)
    train_samples_hash = compute_sha256_bytes(
        json.dumps(sorted(selected_train_ids)).encode("utf-8")
    )

    if run_meta.get("manifest_hash") and run_meta["manifest_hash"] != manifest_hash:
        raise ValueError(
            f"Manifest hash mismatch: run_metadata={run_meta['manifest_hash']} vs file={manifest_hash}"
        )
    if run_meta.get("splits_hash") and run_meta["splits_hash"] != splits_hash:
        raise ValueError(
            f"Splits hash mismatch: run_metadata={run_meta['splits_hash']} vs file={splits_hash}"
        )
    if run_meta.get("train_samples_hash") and run_meta["train_samples_hash"] != train_samples_hash:
        raise ValueError(
            f"Train samples hash mismatch: run_metadata={run_meta['train_samples_hash']} vs computed={train_samples_hash}"
        )
    if cfg2 is not None:
        full_cfg_hash = compute_dict_hash(cfg2)
        if run_meta.get("full_config_hash") and run_meta["full_config_hash"] != full_cfg_hash:
            raise ValueError(
                f"Phase 2 config hash mismatch: run_metadata={run_meta['full_config_hash']} vs config={full_cfg_hash}"
            )

    provenance_hashes = {
        "run_id": run_meta.get("run_id"),
        "full_config_hash": run_meta.get("full_config_hash"),
        "preprocessing_hash": run_meta.get("preprocessing_hash"),
        "manifest_hash": manifest_hash,
        "splits_hash": splits_hash,
        "train_samples_hash": train_samples_hash,
    }

    return {
        "run_dir": run_dir,
        "dataset_dir": dataset_dir,
        "manifest_path": manifest_path,
        "splits_path": splits_path,
        "train_samples_path": train_samples_path,
        "run_meta_path": run_meta_path,
        "records": records,
        "splits": splits,
        "run_meta": run_meta,
        "selected_train_ids": selected_train_ids,
        "provenance_hashes": provenance_hashes,
    }


def _load_roi_pairs(
    records: List[Dict[str, Any]], dataset_dir: Path,
    expected_hw: Tuple[int, int], context: str,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Load legacy PNGs or reconstruct metadata ROIs at the model's [H, W] size."""
    images_bgr: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    loader = SampleLoader(dataset_dir, expected_hw)
    try:
        for record in records:
            paths = ([record['roi_metadata_path']] if record.get('roi_metadata_path') else
                     [record['roi_path'], record['valid_mask_path']])
            for relative_path in paths:
                asset = (dataset_dir / relative_path).resolve()
                if not asset.is_relative_to(dataset_dir):
                    raise ValueError(f"{context} asset outside Phase 2 dataset directory: {asset}")
            image, mask = loader.pair(record)
            if image.shape[:2] != expected_hw or mask.shape[:2] != expected_hw:
                raise ValueError(
                    f"{context} ROI/mask shape mismatch for {record['sample_id']}: "
                    f"expected {expected_hw}, got {image.shape[:2]} and {mask.shape[:2]}"
                )
            images_bgr.append(image)
            masks.append(mask)
    finally:
        loader.close()
    return images_bgr, masks


def load_train_normal_samples(
    run_dir: Path,
    expected_img_size: Tuple[int, int] = (512, 256),
    cfg2: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Loads confirmed `train_normal` ROI images and valid masks matching Phase 2's
    `train_samples.json` (439 samples in `phase2_run_02`).
    Strictly blocks any non-train or non-confirmed-normal sample.
    """
    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    dataset_dir = bundle["dataset_dir"]
    selected_set = set(bundle["selected_train_ids"])
    records_by_id = {r["sample_id"]: r for r in bundle["records"] if r["sample_id"] in selected_set}

    # Preserve deterministic order sorted by sample_id
    train_records = [records_by_id[sid] for sid in sorted(records_by_id.keys())]
    if not train_records:
        raise ValueError(f"No train_normal records found in {dataset_dir}")
    if len(train_records) != len(selected_set):
        missing = sorted(selected_set - set(records_by_id.keys()))
        raise ValueError(f"Missing {len(missing)} selected train_normal records from manifest: {missing[:5]}")

    enforce_train_normal_only(train_records, context="load_train_normal_samples")

    expected_hw = (int(expected_img_size[0]), int(expected_img_size[1]))
    images_bgr, masks = _load_roi_pairs(train_records, dataset_dir, expected_hw, 'Train')

    video_ids = sorted({str(r["video_id"]) for r in train_records})
    group_ids = sorted({str(r.get("group_id", r["video_id"])) for r in train_records})

    return {
        "records": train_records,
        "images_bgr": images_bgr,
        "masks": masks,
        "sample_ids": [r["sample_id"] for r in train_records],
        "video_ids": video_ids,
        "group_ids": group_ids,
        "provenance_hashes": bundle["provenance_hashes"],
        "run_meta": bundle["run_meta"],
    }


def split_train_normal_by_video(
    train_bundle: Dict[str, Any],
    holdout_video_count: int = 2,
    seed: int = 1024,
) -> Dict[str, Any]:
    """
    Splits `train_normal` samples into a primary fit subset and an internal
    normal monitor/normalization subset by `group_id` (video group).

    Used when a model requires internal feature/map statistics or early-stopping
    monitoring without touching `val_calibration` or `test_*`.
    """
    records = train_bundle["records"]
    images_bgr = train_bundle["images_bgr"]
    masks = train_bundle["masks"]

    enforce_train_normal_only(records, context="split_train_normal_by_video")

    groups = sorted({str(r.get("group_id", r["video_id"])) for r in records})
    if holdout_video_count <= 0 or len(groups) <= holdout_video_count:
        raise ValueError(
            f"Cannot split {len(groups)} train_normal groups with holdout_video_count={holdout_video_count}"
        )

    rng = random.Random(int(seed))
    shuffled_groups = list(groups)
    rng.shuffle(shuffled_groups)

    internal_val_groups = set(sorted(shuffled_groups[:holdout_video_count]))
    fit_groups = set(sorted(shuffled_groups[holdout_video_count:]))

    if fit_groups.intersection(internal_val_groups):
        raise ValueError("Group overlap detected in internal train_normal split")

    fit_records, fit_images, fit_masks = [], [], []
    val_records, val_images, val_masks = [], [], []

    for rec, img, msk in zip(records, images_bgr, masks):
        grp = str(rec.get("group_id", rec["video_id"]))
        if grp in internal_val_groups:
            val_records.append(rec)
            val_images.append(img)
            val_masks.append(msk)
        else:
            fit_records.append(rec)
            fit_images.append(img)
            fit_masks.append(msk)

    if not fit_records or not val_records:
        raise ValueError("Internal train_normal split produced an empty partition")

    return {
        "seed": int(seed),
        "fit_records": fit_records,
        "fit_images_bgr": fit_images,
        "fit_masks": fit_masks,
        "fit_sample_ids": [r["sample_id"] for r in fit_records],
        "fit_video_ids": sorted({str(r["video_id"]) for r in fit_records}),
        "fit_group_ids": sorted(fit_groups),
        "internal_val_records": val_records,
        "internal_val_images_bgr": val_images,
        "internal_val_masks": val_masks,
        "internal_val_sample_ids": [r["sample_id"] for r in val_records],
        "internal_val_video_ids": sorted({str(r["video_id"]) for r in val_records}),
        "internal_val_group_ids": sorted(internal_val_groups),
    }


def load_val_calibration_samples(
    run_dir: Path,
    expected_img_size: Tuple[int, int] = (512, 256),
    cfg2: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Loads confirmed normal `val_calibration` ROI images and valid masks from Phase 2
    (425 frames across 4 normal videos in `phase2_run_02`).
    Strictly blocks any test or abnormal sample.
    """
    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    dataset_dir = bundle["dataset_dir"]
    val_records = [
        r for r in bundle["records"]
        if r.get("split") == "val_calibration"
    ]
    if not val_records:
        raise ValueError(f"No val_calibration records found in {dataset_dir}")

    enforce_val_calibration_only(val_records, context="load_val_calibration_samples")

    # Sort deterministically by (video_id, bottle_id, frame_idx, sample_id)
    val_records = sorted(
        val_records,
        key=lambda r: (str(r["video_id"]), int(r.get("bottle_id", 0)), int(r["frame_idx"]), str(r["sample_id"])),
    )

    expected_hw = (int(expected_img_size[0]), int(expected_img_size[1]))
    images_bgr, masks = _load_roi_pairs(val_records, dataset_dir, expected_hw, 'Calibration')

    video_ids = sorted({str(r["video_id"]) for r in val_records})
    group_ids = sorted({str(r.get("group_id", r["video_id"])) for r in val_records})

    return {
        "records": val_records,
        "images_bgr": images_bgr,
        "masks": masks,
        "sample_ids": [r["sample_id"] for r in val_records],
        "video_ids": video_ids,
        "group_ids": group_ids,
        "provenance_hashes": bundle["provenance_hashes"],
        "run_meta": bundle["run_meta"],
    }


def build_test_evaluation_plan(
    project_dir: Path,
    run_dir: Path,
    cfg2: Dict[str, Any],
    data_dir: Optional[Path] = None,
    annotations_dir: Optional[Path] = None,
    include_unverified: bool = False,
    include_train_val: bool = False,
) -> Dict[str, Any]:
    """
    Builds the exact video and frame evaluation plan from `annotations/` and `manifest.jsonl`,
    matching `phase3_frame_benchmark.py`.
    By default, ONLY `test_normal` and `test_anomaly` videos matched via `full_path` are eligible.
    """
    project = Path(project_dir).resolve()
    run_dir = Path(run_dir).resolve()
    data = Path(data_dir).resolve() if data_dir else (project / "data" if (project / "data").is_dir() else project / "dataset")
    annotations = Path(annotations_dir).resolve() if annotations_dir else project / "annotations"

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"MOV .* mtime đổi")
        docs, skipped = annotation_data(annotations, data)

    manifest_file = run_dir / "dataset" / "manifest.jsonl"
    split_records = manifest_splits(manifest_file)
    metadata_mode = (cfg2.get('dataset') or {}).get('backend') == 'metadata'
    metadata_by_video: Dict[str, Dict[int, Dict[str, Any]]] = {}
    if metadata_mode:
        for record in load_manifest_jsonl(manifest_file):
            video_key = normalize_relpath(record['video_relpath'])
            frames = metadata_by_video.setdefault(video_key, {})
            frame_idx = int(record['frame_idx'])
            if frame_idx in frames:
                raise ValueError(f"Ambiguous ROI metadata for {video_key} frame {frame_idx}")
            frames[frame_idx] = record

    per_video: List[Dict[str, Any]] = []
    plan: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    excluded: List[Dict[str, Any]] = []
    preprocessing_warnings: List[Dict[str, Any]] = []

    for key, doc in sorted(docs.items()):
        split, old_vid, how = determine_split(key, split_records)
        cfg_mismatch = [] if metadata_mode else inspect_phase1_consistency(doc["cfg"], cfg2)
        if metadata_mode:
            doc['metadata_records'] = metadata_by_video.get(key, {})
            doc['metadata_dataset_dir'] = run_dir / 'dataset'
        if cfg_mismatch:
            preprocessing_warnings.append({"video": doc["rel"], "differences": cfg_mismatch})

        eligible = (
            split in TEST_SPLITS
            or (split in EXPLORATORY_SPLITS and include_unverified)
            or (include_train_val and split in TRAIN_SPLITS)
        )
        if split in ("ambiguous", "possible_train_val"):
            eligible = False

        n_selected = len(doc["selected"])
        row = {
            "video": doc["rel"],
            "split": split,
            "split_match_method": how,
            "selected": n_selected,
            "included": bool(eligible),
            "scored": 0,
            "errors": 0,
            "phase2_video_id": old_vid,
            "preprocess_matches_phase2": not bool(cfg_mismatch),
        }
        per_video.append(row)
        if n_selected and eligible:
            plan.append((key, doc, row))
        elif n_selected:
            excluded.append({
                "video": doc["rel"],
                "split": split,
                "reason": how,
                "selected_frames": n_selected,
            })

    return {
        "docs": docs,
        "skipped": skipped,
        "per_video": per_video,
        "plan": plan,
        "excluded": excluded,
        "preprocessing_warnings": preprocessing_warnings,
        "data_dir": data,
        "annotations_dir": annotations,
    }


def _video_cache_dir(
    cache_root: Path,
    doc: Dict[str, Any],
    preprocessing_hash: str,
) -> Path:
    info = doc.get("source_info", {})
    size_bytes = info.get("file_size_bytes", doc["source"].stat().st_size)
    cfg_hash = doc.get("cfg_hash", "")
    raw_key = f"{normalize_relpath(doc['rel'])}|{size_bytes}|{cfg_hash}|{preprocessing_hash}"
    digest = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:20]
    safe_stem = normalize_relpath(doc["rel"]).replace("/", "__")
    return cache_root / f"{safe_stem}_{digest}"


def iter_video_reconstructed_rois(
    doc: Dict[str, Any],
    expected_img_size: Tuple[int, int] = (512, 256),
    cache_root: Optional[Path] = None,
    preprocessing_hash: str = "",
) -> Iterator[Tuple[int, Dict[str, Any], Optional[np.ndarray], Optional[np.ndarray], Optional[str]]]:
    """
    Yields `(frame_idx, annotation_dict, roi_bgr, valid_mask, error_reason)` for all selected
    frames in `doc['selected']` in ascending `frame_idx` order.

    If `cache_root` is provided, stores/loads verified lossless `.npz` caches of `(roi, mask)`
    so that multiple models evaluate the exact same reconstructed canonical liquid ROIs
    without re-decoding HEVC/MOV video streams repeatedly.
    """
    cfg1 = doc["cfg"]
    metadata_mode = 'metadata_records' in doc
    if not metadata_mode and (cfg1.canonical_bottle_height, cfg1.canonical_bottle_width) != tuple(expected_img_size):
        raise ValueError(
            f"{doc['rel']}: canonical input size {(cfg1.canonical_bottle_height, cfg1.canonical_bottle_width)} "
            f"does not match expected {expected_img_size}"
        )

    selected = doc["selected"]
    sorted_indices = sorted(selected.keys())
    if not sorted_indices:
        return

    vid_cache_dir: Optional[Path] = None
    if cache_root is not None:
        metadata_records = doc.get('metadata_records', {})
        metadata_identity = (next(iter(metadata_records.values()))['roi_metadata_sha256']
                             if metadata_records else 'missing')
        cache_identity = (f"{preprocessing_hash}|metadata:{metadata_identity}"
                          if metadata_mode else preprocessing_hash)
        size_root = Path(cache_root) / f"{expected_img_size[0]}x{expected_img_size[1]}"
        vid_cache_dir = _video_cache_dir(size_root, doc, cache_identity)
        # Check if all selected frames are already cached
        all_cached = vid_cache_dir.is_dir() and all(
            (vid_cache_dir / f"frame_{idx:06d}.npz").is_file() for idx in sorted_indices
        )
        if all_cached:
            for idx in sorted_indices:
                ann = selected[idx]
                npz_path = vid_cache_dir / f"frame_{idx:06d}.npz"
                try:
                    with np.load(str(npz_path)) as data:
                        roi = data["roi"]
                        mask = data["mask"]
                    yield idx, ann, roi, mask, None
                except Exception as exc:
                    yield idx, ann, None, None, f"cache_read_error: {exc}"
            return
        vid_cache_dir.mkdir(parents=True, exist_ok=True)

    if metadata_mode:
        segmenter = None
        roi_reader = ROIReader()
    elif cfg1.segmentation_mode == "temporal_median":
        bg = build_temporal_median_background(doc["source"], cfg1)
        segmenter = BottleSegmenter(bg, cfg1)
    else:
        segmenter = BottleSegmenter(None, cfg1)

    needed = set(sorted_indices)
    last_idx = max(needed)
    capture = cv2.VideoCapture(str(doc["source"]))
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open MOV/HEVC source video: {doc['source']}")

    idx = 0
    try:
        while idx <= last_idx and needed:
            ok, frame = capture.read()
            if not ok:
                break
            if idx in needed:
                ann = selected[idx]
                try:
                    if metadata_mode:
                        record = doc['metadata_records'].get(idx)
                        if record is None:
                            raise ValueError('Missing accepted Phase 1 ROI metadata for selected frame')
                        loaded = roi_reader.get_roi(
                            record, doc['metadata_dataset_dir'],
                            tuple(expected_img_size[::-1]), frame=frame,
                        )
                        roi, mask = loaded['image'], loaded['mask']
                    else:
                        roi, mask, _ = reconstruct_roi(frame, ann, cfg1, segmenter)
                    if vid_cache_dir is not None:
                        tmp_npz = vid_cache_dir / f"frame_{idx:06d}_tmp.npz"
                        final_npz = vid_cache_dir / f"frame_{idx:06d}.npz"
                        np.savez(str(tmp_npz), roi=roi, mask=mask)
                        tmp_npz.replace(final_npz)
                    yield idx, ann, roi, mask, None
                except Exception as exc:
                    yield idx, ann, None, None, str(exc)
                needed.remove(idx)
            idx += 1
    finally:
        capture.release()
        if metadata_mode:
            roi_reader.close()

    for remaining in sorted(needed):
        yield remaining, selected[remaining], None, None, "video_ended_or_not_decoded"
