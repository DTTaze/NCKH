"""
Milestone B — Manifest and Split Script.

Scans exported canonical dataset, validates data contracts on all records,
records rejections to dataset_rejections.jsonl, assigns group-disjoint splits,
subsamples training frames, and generates run_metadata.json.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import yaml

from src.phase1.adapter import (
    PreprocessConfig,
    compute_video_id,
    discover_videos,
    safe_video_stem,
    video_category,
)
from src.phase2.manifest import (
    generate_splits,
    metadata_records,
    sample_train_records,
    save_manifest_jsonl,
    save_rejections_jsonl,
    validate_all_records,
    validate_sample_contract,
)
from src.phase2.provenance import (
    atomic_save,
    create_run_metadata,
    save_run_metadata,
)


def run_split(
    config_path: Path,
    run_dir_override: Path | None = None,
    validate_contract: bool = True,
) -> None:
    config_path = Path(config_path).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    run_id = cfg_dict.get("run_id", "phase2_run_01")
    paths = cfg_dict.get("paths", {})
    dataset_dir = Path(paths.get("dataset_dir", "data")).resolve()
    phase1_output_dir = Path(paths.get("phase1_output_dir", "output/phase1_preprocessing_new_data")).resolve()
    output_base_dir = Path(paths.get("output_base_dir", "output/phase2_baselines")).resolve()

    run_dir = run_dir_override.resolve() if run_dir_override else output_base_dir / run_id
    out_dataset_dir = run_dir / "dataset"
    canonical_dir = out_dataset_dir / "canonical_liquid_roi"
    reports_dir = run_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    metadata_mode = cfg_dict.get("dataset", {}).get("backend") == "metadata"
    if (run_dir / "run_metadata.json").exists():
        raise FileExistsError("Run already has provenance; use a new run directory")
    if not metadata_mode and not canonical_dir.is_dir():
        raise FileNotFoundError(f"Canonical ROI directory not found: {canonical_dir}. Run export first.")

    prep_cfg = PreprocessConfig.from_dict(cfg_dict.get("preprocessing", {}))
    cfg_hash = prep_cfg.config_hash()

    print(f"==================================================")
    print(f"Phase 2 Milestone B — Manifest & Split Generation")
    print(f"Run Directory: {run_dir}")
    print(f"Dataset Root:  {out_dataset_dir}")
    print(f"==================================================")

    # 1. Video lookups indexed by (category, stem) to prevent collision
    excluded_dirs = set(cfg_dict.get("discovery", {}).get("excluded_directories", ["Trên xuống"]))
    video_exts = set(cfg_dict.get("discovery", {}).get("video_extensions", [".mov", ".mp4", ".avi", ".mkv"]))
    videos = discover_videos(dataset_dir, excluded_dirs=excluded_dirs, video_exts=video_exts)

    video_lookup: Dict[Tuple[str, str], Path] = {}
    video_id_lookup: Dict[str, Path] = {}
    for v in videos:
        cat = video_category(v, dataset_dir)
        vid_id = compute_video_id(v, dataset_dir)
        video_lookup[(cat, v.stem)] = v
        video_id_lookup[vid_id] = v

    # Load metadata caches indexed by video_id
    # metadata format: (video_id, bottle_id, frame_idx) -> dict
    frame_meta_cache: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
    fps_cache: Dict[str, float] = {}

    for v in ([] if metadata_mode else videos):
        cat = video_category(v, dataset_dir)
        vid_id = compute_video_id(v, dataset_dir)
        stem_safe = safe_video_stem(v, dataset_dir)

        p2_meta = out_dataset_dir / "metadata" / f"{stem_safe}_frames.jsonl"
        p1_meta = phase1_output_dir / "reports" / f"{stem_safe}_frames.jsonl"
        report_file = p2_meta if p2_meta.is_file() else p1_meta

        timestamps: Dict[int, float] = {}
        fps = 30.0

        if report_file.is_file():
            with open(report_file, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    f_idx = rec.get("frame_idx")
                    b_id = rec.get("bottle_id", 1)
                    t_ms = rec.get("timestamp_ms", float(f_idx) * 1000.0 / 30.0)
                    timestamps[f_idx] = t_ms
                    frame_meta_cache[(vid_id, b_id, f_idx)] = rec

            if len(timestamps) > 1:
                times = sorted(timestamps.values())
                diffs = [times[i + 1] - times[i] for i in range(len(times) - 1) if times[i + 1] > times[i]]
                if diffs:
                    median_dt = float(np.median(diffs))
                    if median_dt > 0:
                        fps = round(1000.0 / median_dt, 2)
        fps_cache[vid_id] = fps

    # 2. Scan physical files in canonical directory
    raw_records: List[Dict[str, Any]] = []
    frame_pat = re.compile(r"frame_(\d+)\.png")
    bottle_pat = re.compile(r"bottle_(\d+)")

    for cat_dir in ([] if metadata_mode else canonical_dir.iterdir()):
        if not cat_dir.is_dir():
            continue
        cat_name = cat_dir.name
        for vid_dir in cat_dir.iterdir():
            if not vid_dir.is_dir():
                continue
            v_stem = vid_dir.name
            v_file = video_lookup.get((cat_name, v_stem))
            if v_file is None:
                # Fallback search by stem
                candidates = [v for v in videos if v.stem == v_stem]
                if candidates:
                    v_file = candidates[0]
                else:
                    continue

            rel_posix = v_file.relative_to(dataset_dir).as_posix()
            vid_id = compute_video_id(v_file, dataset_dir)
            fps = fps_cache.get(vid_id, 30.0)

            for b_dir in vid_dir.glob("bottle_*"):
                b_match = bottle_pat.search(b_dir.name)
                b_id = int(b_match.group(1)) if b_match else 1
                art_dir = b_dir / "artifacts"

                for roi_path in b_dir.glob("frame_*.png"):
                    f_match = frame_pat.search(roi_path.name)
                    if not f_match:
                        continue
                    f_idx = int(f_match.group(1))

                    sample_id = f"{vid_id}_b{b_id:04d}_f{f_idx:06d}"
                    meta_entry = frame_meta_cache.get((vid_id, b_id, f_idx), {})
                    t_ms = meta_entry.get("timestamp_ms", float(f_idx) * 1000.0 / max(1.0, fps))

                    rel_roi = roi_path.relative_to(out_dataset_dir).as_posix()
                    rel_mask = (art_dir / f"frame_{f_idx:06d}_liquid_valid_mask.png").relative_to(out_dataset_dir).as_posix()
                    rel_weight = (art_dir / f"frame_{f_idx:06d}_liquid_weight_mask.npz").relative_to(out_dataset_dir).as_posix()
                    rel_canonical = (art_dir / f"frame_{f_idx:06d}_canonical_bottle.png").relative_to(out_dataset_dir).as_posix()
                    rel_bottle_mask = (art_dir / f"frame_{f_idx:06d}_canonical_bottle_mask.png").relative_to(out_dataset_dir).as_posix()

                    record = {
                        "sample_id": sample_id,
                        "video_id": vid_id,
                        "video_relpath": rel_posix,
                        "bottle_id": b_id,
                        "group_id": vid_id,  # session/video grouping
                        "category": cat_name,
                        "label": "unknown",
                        "label_status": "pending",
                        "split": "unlabeled_review",
                        "frame_idx": f_idx,
                        "timestamp_ms": round(float(t_ms), 2),
                        "quality_ok": meta_entry.get("quality_ok", True),
                        "roi_path": rel_roi,
                        "valid_mask_path": rel_mask,
                        "weight_path": rel_weight,
                        "canonical_bottle_path": rel_canonical,
                        "canonical_bottle_mask_path": rel_bottle_mask,
                        "preprocessing_hash": cfg_hash,
                        "source_fps": fps,
                    }
                    raw_records.append(record)

    if metadata_mode:
        raw_records = metadata_records(out_dataset_dir / "metadata", out_dataset_dir, cfg_hash)
        if not raw_records:
            raise ValueError("No accepted metadata samples; run export first")

    raw_records.sort(key=lambda x: (x["category"], x["video_id"], x["bottle_id"], x["frame_idx"]))
    print(f"Scanned {len(raw_records)} canonical frames.")

    # 3. Complete contract validation of ALL records
    manifest_records: List[Dict[str, Any]] = raw_records
    rejections: List[Dict[str, Any]] = []

    if validate_contract:
        print("Validating data contracts across ALL records...")
        valid_records, rejected_records = validate_all_records(raw_records, out_dataset_dir)
        rejections = rejected_records
        manifest_records = valid_records

        rejections_path = reports_dir / "dataset_rejections.jsonl"
        save_rejections_jsonl(rejections, rejections_path)

        if rejections:
            print(f"Found {len(rejections)} rejected records! Details written to: {rejections_path}")
        else:
            print(f"Contract validation passed: 100% of {len(manifest_records)} records are valid.")

    # 4. Generate splits with label roles
    label_roles_file = out_dataset_dir / "label_roles.json"
    if label_roles_file.is_file():
        with open(label_roles_file, "r", encoding="utf-8") as f:
            label_roles = json.load(f)
    else:
        label_roles = cfg_dict.get("label_roles", {})

    split_cfg = cfg_dict.get("split", {})
    seed = split_cfg.get("seed", 42)
    n_train = split_cfg.get("normal_train_count", 12)
    n_val = split_cfg.get("normal_val_count", 4)
    n_test = split_cfg.get("normal_test_count", 4)

    splits, updated_records = generate_splits(
        manifest_records,
        seed=seed,
        normal_train_count=n_train,
        normal_val_count=n_val,
        normal_test_count=n_test,
        label_roles=label_roles,
    )

    # 5. Training subsampling strictly from confirmed normal train
    t_samp = split_cfg.get("train_sampling", {})
    min_dt = t_samp.get("min_time_delta_ms", 100.0)
    max_f = t_samp.get("max_frames_per_video", 40)
    train_sample_ids = sample_train_records(updated_records, min_time_delta_ms=min_dt, max_frames_per_video=max_f)

    # 6. Save outputs atomically
    manifest_path = out_dataset_dir / "manifest.jsonl"
    save_manifest_jsonl(updated_records, manifest_path)

    splits_path = out_dataset_dir / "splits.json"
    atomic_save(splits_path, lambda tmp: tmp.write_text(json.dumps(splits, indent=2, ensure_ascii=False), encoding="utf-8"))

    roles_path = out_dataset_dir / "label_roles.json"
    atomic_save(roles_path, lambda tmp: tmp.write_text(json.dumps(label_roles, indent=2, ensure_ascii=False), encoding="utf-8"))

    train_samp_path = out_dataset_dir / "train_samples.json"
    train_sample_dict = {
        "selected_sample_ids": train_sample_ids,
        "min_time_delta_ms": min_dt,
        "max_frames_per_video": max_f,
        "seed": seed,
        "sample_count": len(train_sample_ids),
    }
    atomic_save(train_samp_path, lambda tmp: tmp.write_text(json.dumps(train_sample_dict, indent=2, ensure_ascii=False), encoding="utf-8"))

    # 7. Create and save run_metadata.json
    run_meta = create_run_metadata(
        run_id=run_id,
        dataset_root=out_dataset_dir,
        cfg_dict=cfg_dict,
        preprocessing_hash=cfg_hash,
        manifest_path=manifest_path,
        splits_path=splits_path,
        label_roles=label_roles,
        train_samples=train_sample_ids,
        extra_notes=[
            f"Run {run_id} locked manifest and split metadata.",
            f"Normal training subsampled {len(train_sample_ids)} frames across {len(splits['train_normal'])} normal videos.",
        ],
    )
    meta_path = run_dir / "run_metadata.json"
    save_run_metadata(run_meta, meta_path)

    # Print summary
    split_counts: Dict[str, int] = {}
    for r in updated_records:
        split_counts[r["split"]] = split_counts.get(r["split"], 0) + 1

    print("\nDataset split summary:")
    for s_name, count in sorted(split_counts.items()):
        v_count = len(splits.get(s_name, []))
        print(f"  - {s_name:18s}: {v_count:2d} videos | {count:5d} frames")
    print(f"  - train_normal subsampled: {len(train_sample_ids)} frames selected for model fitting.")
    print(f"Manifest written to:     {manifest_path}")
    print(f"Splits written to:       {splits_path}")
    print(f"Run metadata written to: {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Milestone B: Manifest and Splits")
    parser.add_argument("--config", type=str, default="configs/phase2_baselines.yaml", help="Path to configuration YAML")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory override")
    parser.add_argument("--no-validate", action="store_true", help="Skip contract validation")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else None
    run_split(Path(args.config), run_dir, validate_contract=not args.no_validate)


if __name__ == "__main__":
    main()
