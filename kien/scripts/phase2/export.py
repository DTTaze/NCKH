"""
Milestone A2 — Dataset Export Script.

Exports canonical liquid ROIs, bottle crops, valid masks, and float32 weight masks
to Phase 2 dataset folder (<run_dir>/dataset/canonical_liquid_roi) for all video categories.
Normal videos can be reused from Phase 1 via instantaneous hardlink/copy.
Existing exported runs can also be reused via --reuse-run.
Abnormal videos can be processed using the Phase 1 PreprocessingPipeline.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
from tqdm import tqdm
import yaml

from src.phase1.adapter import (
    PreprocessConfig,
    PreprocessingPipeline,
    compute_video_id,
    discover_videos,
    is_normal_video,
    safe_video_stem,
    video_category,
    write_image,
)


def export_from_phase1_normal(
    phase1_cat_dir: Path,
    out_cat_dir: Path,
) -> int:
    """
    Hardlinks or copies normal canonical frames and artifacts from Phase 1 output.
    """
    exported_count = 0
    if not phase1_cat_dir.is_dir():
        return 0

    for video_dir in phase1_cat_dir.iterdir():
        if not video_dir.is_dir():
            continue
        dst_vid_dir = out_cat_dir / video_dir.name
        for bottle_dir in video_dir.glob("bottle_*"):
            dst_bottle_dir = dst_vid_dir / bottle_dir.name
            dst_bottle_dir.mkdir(parents=True, exist_ok=True)
            dst_art_dir = dst_bottle_dir / "artifacts"
            dst_art_dir.mkdir(exist_ok=True)

            src_art_dir = bottle_dir / "artifacts"

            for roi_file in bottle_dir.glob("frame_*.png"):
                dst_roi = dst_bottle_dir / roi_file.name
                if not dst_roi.exists():
                    try:
                        os.link(roi_file, dst_roi)
                    except Exception:
                        shutil.copy2(roi_file, dst_roi)
                exported_count += 1

            if src_art_dir.is_dir():
                for art_file in src_art_dir.iterdir():
                    dst_art = dst_art_dir / art_file.name
                    if not dst_art.exists():
                        try:
                            os.link(art_file, dst_art)
                        except Exception:
                            shutil.copy2(art_file, dst_art)

    return exported_count


def export_reuse_run(
    source_run_dataset_dir: Path,
    target_dataset_dir: Path,
) -> int:
    """
    Reuses existing canonical ROIs and metadata from a prior run via hardlink/copy.
    """
    src_canon = source_run_dataset_dir / "canonical_liquid_roi"
    dst_canon = target_dataset_dir / "canonical_liquid_roi"
    src_meta = source_run_dataset_dir / "metadata"
    dst_meta = target_dataset_dir / "metadata"

    dst_canon.mkdir(parents=True, exist_ok=True)
    dst_meta.mkdir(parents=True, exist_ok=True)

    count = 0
    if src_canon.is_dir():
        for cat_dir in src_canon.iterdir():
            if not cat_dir.is_dir():
                continue
            for vid_dir in cat_dir.iterdir():
                if not vid_dir.is_dir():
                    continue
                dst_vid = dst_canon / cat_dir.name / vid_dir.name
                for b_dir in vid_dir.glob("bottle_*"):
                    dst_b = dst_vid / b_dir.name
                    dst_b.mkdir(parents=True, exist_ok=True)
                    dst_art = dst_b / "artifacts"
                    dst_art.mkdir(exist_ok=True)

                    for f in b_dir.glob("frame_*.png"):
                        df = dst_b / f.name
                        if not df.exists():
                            try:
                                os.link(f, df)
                            except Exception:
                                shutil.copy2(f, df)
                        count += 1

                    s_art = b_dir / "artifacts"
                    if s_art.is_dir():
                        for af in s_art.iterdir():
                            daf = dst_art / af.name
                            if not daf.exists():
                                try:
                                    os.link(af, daf)
                                except Exception:
                                    shutil.copy2(af, daf)

    if src_meta.is_dir():
        for mf in src_meta.glob("*.jsonl"):
            dmf = dst_meta / mf.name
            if not dmf.exists():
                try:
                    os.link(mf, dmf)
                except Exception:
                    shutil.copy2(mf, dmf)

    return count


from src.phase1.roi import encode_metadata, file_hash, SCHEMA


def process_and_export_video(
    video_path: Path,
    dataset_dir: Path,
    out_canonical_dir: Path,
    metadata_dir: Path,
    cfg: PreprocessConfig,
    max_frames: Optional[int] = None,
    force_recompute: bool = False,
    export_png: bool = False,
) -> Tuple[int, int]:
    """
    Process video using PreprocessingPipeline and export canonical ROI and artifacts.
    Returns (accepted_frames, total_frames).
    """
    rel = video_path.relative_to(dataset_dir)
    cat = video_category(video_path, dataset_dir)
    vid_id = compute_video_id(video_path, dataset_dir)
    stem_safe = safe_video_stem(video_path, dataset_dir)

    roi_vid_dir = out_canonical_dir / cat / video_path.stem
    meta_file = metadata_dir / f"{stem_safe}_frames.jsonl"

    if meta_file.is_file():
        rows = [json.loads(line) for line in meta_file.read_text(encoding='utf-8').splitlines() if line.strip()]
        if not force_recompute and rows and all(r.get('schema_version') == SCHEMA and r.get('preprocessing_hash') == cfg.config_hash() for r in rows):
            if rows[0]['source_sha256'] != file_hash(video_path):
                raise ValueError('Source identity changed; use a new run directory')
            source_count = rows[0].get('source_frame_count')
            requested = source_count if max_frames is None else min(source_count or max_frames, max_frames)
            if source_count is None or len(rows) < requested:
                raise ValueError('Existing metadata is a partial export; use a new run directory for complete export')
            if export_png and not roi_vid_dir.is_dir():
                raise ValueError('Existing metadata has no debug PNGs; reconstruct previews through SampleLoader')
            return sum(bool(r['quality_ok']) for r in rows), len(rows)
        raise FileExistsError(f'Refusing to replace ROI metadata: {meta_file}. Use a new run directory.')
    source_hash = file_hash(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit = total if max_frames is None else min(total, max_frames)

    pipeline = PreprocessingPipeline(video_path, cfg)
    accepted_count = 0
    records: List[Dict[str, Any]] = []

    try:
        for frame_idx in range(limit):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError(f"Failed to decode source frame {frame_idx}: {video_path}")
            result = pipeline.process(frame, frame_idx, fps)
            source_timestamp = cap.get(cv2.CAP_PROP_POS_MSEC)
            if source_timestamp >= 0:
                result["timestamp_ms"] = float(source_timestamp)

            metadata = encode_metadata(result, cfg, video_path, vid_id, fps, source_hash)
            metadata.update(video=rel.as_posix(), category=cat, source_frame_count=total)
            records.append(metadata)

            if result["quality_ok"]:
                accepted_count += 1
            if result["quality_ok"] and export_png:
                bottle_id = int(result["bottle_id"])
                bottle_dir = roi_vid_dir / f"bottle_{bottle_id:04d}"
                art_dir = bottle_dir / "artifacts"
                bottle_dir.mkdir(parents=True, exist_ok=True)
                art_dir.mkdir(exist_ok=True)

                frame_name = f"frame_{frame_idx:06d}"
                write_image(bottle_dir / f"{frame_name}.png", result["liquid_roi"])
                write_image(art_dir / f"{frame_name}_canonical_bottle.png", result["canonical_bottle"])
                write_image(art_dir / f"{frame_name}_canonical_bottle_mask.png", result["canonical_bottle_mask"])
                write_image(art_dir / f"{frame_name}_liquid_valid_mask.png", result["liquid_valid_mask"])
                np.savez_compressed(
                    art_dir / f"{frame_name}_liquid_weight_mask.npz",
                    weight=result["liquid_weight_mask"].astype(np.float32),
                )
    finally:
        cap.release()

    meta_file.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return accepted_count, len(records)


def run_export(
    config_path: Path,
    run_dir_override: Optional[Path] = None,
    reuse_phase1: bool = True,
    reuse_run: Optional[Path] = None,
    force_recompute: bool = False,
    max_frames: Optional[int] = None,
    categories: Optional[List[str]] = None,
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
    out_canonical_dir = out_dataset_dir / "canonical_liquid_roi"
    out_metadata_dir = out_dataset_dir / "metadata"

    out_canonical_dir.mkdir(parents=True, exist_ok=True)
    out_metadata_dir.mkdir(parents=True, exist_ok=True)

    prep_cfg = PreprocessConfig.from_dict(cfg_dict.get("preprocessing", {}))

    print(f"==================================================")
    print(f"Phase 2 Milestone A2 — Dataset Export")
    print(f"Run Directory:        {run_dir}")
    print(f"Canonical Target Dir: {out_canonical_dir}")
    print(f"==================================================")

    # 1. Reuse existing run if requested
    if reuse_run and cfg_dict.get('dataset', {}).get('backend') == 'metadata':
        source = Path(reuse_run).resolve()
        source = source/'dataset' if (source/'dataset').is_dir() else source
        metadata_source = source/'metadata' if (source/'metadata').is_dir() else source/'reports'
        files = sorted(metadata_source.glob('*_frames.jsonl'))
        if not files:
            raise ValueError('No reconstructible ROI metadata to reuse')
        for path in files:
            target = out_metadata_dir/path.name
            if target.exists():
                raise FileExistsError(target)
            shutil.copy2(path, target)
        return
    if reuse_run:
        reuse_run_p = Path(reuse_run).resolve()
        src_ds = reuse_run_p / "dataset" if (reuse_run_p / "dataset").is_dir() else reuse_run_p
        print(f"Reusing dataset from prior run: {src_ds}...")
        reused = export_reuse_run(src_ds, out_dataset_dir)
        print(f"Linked/copied {reused} canonical frames from prior run.")
        return

    # 2. Reuse Normal videos from Phase 1 if enabled
    if reuse_phase1 and cfg_dict.get("dataset", {}).get("backend", "legacy_png") == "legacy_png":
        phase1_norm_dir = phase1_output_dir / "canonical_liquid_roi" / "bình thường"
        out_norm_dir = out_canonical_dir / "bình thường"
        print("Reusing normal canonical ROIs from Phase 1 output...")
        norm_count = export_from_phase1_normal(phase1_norm_dir, out_norm_dir)
        print(f"Linked/copied {norm_count} normal frames from Phase 1.")

    # 3. Discover videos
    excluded_dirs = set(cfg_dict.get("discovery", {}).get("excluded_directories", ["Trên xuống"]))
    video_exts = set(cfg_dict.get("discovery", {}).get("video_extensions", [".mov", ".mp4", ".avi", ".mkv"]))
    videos = discover_videos(dataset_dir, excluded_dirs=excluded_dirs, video_exts=video_exts)

    if categories:
        target_cats = set(categories)
        videos = [v for v in videos if video_category(v, dataset_dir) in target_cats]

    total_exported = 0
    for vpath in tqdm(videos, desc="Exporting videos"):
        cat = video_category(vpath, dataset_dir)
        if cat == "bình thường" and reuse_phase1 and not force_recompute and cfg_dict.get("dataset", {}).get("backend", "legacy_png") == "legacy_png":
            continue

        acc, tot = process_and_export_video(
            video_path=vpath,
            dataset_dir=dataset_dir,
            out_canonical_dir=out_canonical_dir,
            metadata_dir=out_metadata_dir,
            cfg=prep_cfg,
            max_frames=max_frames,
            force_recompute=force_recompute,
            export_png=cfg_dict.get("dataset", {}).get("export_png", False) or cfg_dict.get("dataset", {}).get("backend", "legacy_png") == "legacy_png",
        )
        total_exported += acc

    print(f"\nDataset export completed!")
    print(f"Canonical ROIs available in: {out_canonical_dir}")


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Milestone A2: Dataset Export")
    parser.add_argument("--config", type=str, default="configs/phase2_baselines.yaml", help="Path to configuration YAML")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory override")
    parser.add_argument("--reuse-run", type=str, default=None, help="Reuse canonical dataset from existing run directory")
    parser.add_argument("--no-reuse-phase1", action="store_true", help="Do not reuse normal canonical ROIs from Phase 1")
    parser.add_argument("--force-recompute", action="store_true", help="Force recomputation of all videos")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional smoke-test frame limit; default processes complete videos")
    parser.add_argument("--categories", nargs="+", default=None, help="Optional category filter")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else None
    reuse_run = Path(args.reuse_run) if args.reuse_run else None
    run_export(
        config_path=Path(args.config),
        run_dir_override=run_dir,
        reuse_phase1=not args.no_reuse_phase1,
        reuse_run=reuse_run,
        force_recompute=args.force_recompute,
        max_frames=args.max_frames,
        categories=args.categories,
    )


if __name__ == "__main__":
    main()
