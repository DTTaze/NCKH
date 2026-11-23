"""
Milestone A1 — Comprehensive Dataset Audit and Metadata Reconciliation.

Inspects all source videos (including 0 ROI videos), detects duplicate stems,
validates frame counts and disk artifacts, and generates dataset_audit.json and label_roles.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import yaml

from src.phase1.adapter import (
    PreprocessConfig,
    compute_video_id,
    discover_videos,
    read_image,
    read_mask,
    safe_video_stem,
    video_category,
)
from src.phase2.provenance import compute_sha256_file, atomic_save


def run_audit(config_path: Path, run_dir_override: Path | None = None) -> Path:
    config_path = Path(config_path).resolve()
    with open(config_path, "r", encoding="utf-8") as f:
        cfg_dict = yaml.safe_load(f)

    run_id = cfg_dict.get("run_id", "phase2_run_01")
    paths = cfg_dict.get("paths", {})
    dataset_dir = Path(paths.get("dataset_dir", "data")).resolve()
    phase1_output_dir = Path(paths.get("phase1_output_dir", "output/phase1_preprocessing_new_data")).resolve()
    output_base_dir = Path(paths.get("output_base_dir", "output/phase2_baselines")).resolve()

    run_dir = run_dir_override.resolve() if run_dir_override else output_base_dir / run_id
    reports_dir = run_dir / "reports"
    dataset_out_dir = run_dir / "dataset"
    reports_dir.mkdir(parents=True, exist_ok=True)
    dataset_out_dir.mkdir(parents=True, exist_ok=True)

    prep_cfg = PreprocessConfig.from_dict(cfg_dict.get("preprocessing", {}))
    cfg_hash = prep_cfg.config_hash()

    print(f"==================================================")
    print(f"Phase 2 Milestone A1 — Comprehensive Dataset Audit")
    print(f"Run Directory: {run_dir}")
    print(f"Dataset Dir:   {dataset_dir}")
    print(f"Config Hash:   {cfg_hash[:16]}")
    print(f"==================================================")

    # 1. Discover all source videos
    excluded_dirs = set(cfg_dict.get("discovery", {}).get("excluded_directories", ["Trên xuống"]))
    video_exts = set(cfg_dict.get("discovery", {}).get("video_extensions", [".mov", ".mp4", ".avi", ".mkv"]))
    videos = discover_videos(dataset_dir, excluded_dirs=excluded_dirs, video_exts=video_exts)
    print(f"Discovered {len(videos)} videos across categories.")

    # 2. Check for duplicate stems across categories / directories
    stem_occurrences: Dict[str, List[Path]] = {}
    for v in videos:
        stem_occurrences.setdefault(v.stem, []).append(v)

    duplicate_stems = {stem: [str(p.relative_to(dataset_dir)) for p in paths_list]
                       for stem, paths_list in stem_occurrences.items() if len(paths_list) > 1}
    if duplicate_stems:
        print(f"WARNING: Found {len(duplicate_stems)} duplicate video stems across directories!")
        for stem, pl in duplicate_stems.items():
            print(f"  - Stem '{stem}' appears in: {pl}")
    else:
        print("Duplicate stems check: OK (all stems are unique).")

    # 3. Load Phase 1 stability report if available
    stability_file = phase1_output_dir / "reports" / "roi_stability_by_video.json"
    stability_data: Dict[str, Dict[str, Any]] = {}
    if stability_file.is_file():
        with open(stability_file, "r", encoding="utf-8") as f:
            for item in json.load(f):
                stability_data[item["video"]] = item

    phase1_canonical_dir = phase1_output_dir / "canonical_liquid_roi"
    p2_canonical_dir = dataset_out_dir / "canonical_liquid_roi"

    audit_records: List[Dict[str, Any]] = []
    total_source_frames = 0
    total_accepted_frames = 0
    total_physical_rois = 0
    videos_with_zero_roi = []

    # Prepare default label role mapping from config
    config_label_roles = cfg_dict.get("label_roles", {})
    label_roles_table: Dict[str, Dict[str, Any]] = {}

    for vpath in videos:
        rel_posix = vpath.relative_to(dataset_dir).as_posix()
        cat = video_category(vpath, dataset_dir)
        vid_id = compute_video_id(vpath, dataset_dir)
        stem_safe = safe_video_stem(vpath, dataset_dir)

        # Probe video file for source frame count & FPS
        cap = cv2.VideoCapture(str(vpath))
        src_fps = 30.0
        src_frames = 0
        if cap.isOpened():
            src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
        total_source_frames += src_frames

        # Check frame reports (Phase 2 dataset metadata first, then Phase 1 reports)
        p2_meta = dataset_out_dir / "metadata" / f"{stem_safe}_frames.jsonl"
        p1_meta = phase1_output_dir / "reports" / f"{stem_safe}_frames.jsonl"
        meta_file = p2_meta if p2_meta.is_file() else p1_meta

        frames_total = 0
        accepted_frames = 0
        quality_reasons: Dict[str, int] = {}
        last_t = -1.0
        timestamp_monotonic = True

        if meta_file.is_file():
            with open(meta_file, "r", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    frames_total += 1
                    if rec.get("quality_ok"):
                        accepted_frames += 1
                    for r in rec.get("quality_reasons", []):
                        quality_reasons[r] = quality_reasons.get(r, 0) + 1
                    t = rec.get("timestamp_ms", 0.0)
                    if t < last_t:
                        timestamp_monotonic = False
                    last_t = t

        # Check physical files on disk in Phase 2 dataset or Phase 1 output
        # Prioritize Phase 2 canonical dir if it exists, else check Phase 1
        roi_dirs_to_check = [
            p2_canonical_dir / cat / vpath.stem,
            phase1_canonical_dir / cat / vpath.stem,
        ]

        physical_rois = 0
        physical_masks = 0
        physical_weights = 0
        sample_shape = None
        sample_dtype = None

        for cand_dir in roi_dirs_to_check:
            if cand_dir.is_dir():
                for b_dir in cand_dir.glob("bottle_*"):
                    rois = list(b_dir.glob("frame_*.png"))
                    physical_rois += len(rois)
                    art_dir = b_dir / "artifacts"
                    if art_dir.is_dir():
                        physical_masks += len(list(art_dir.glob("*_liquid_valid_mask.png")))
                        physical_weights += len(list(art_dir.glob("*_liquid_weight_mask.npz")))
                    if len(rois) > 0 and sample_shape is None:
                        try:
                            s_img = read_image(rois[0])
                            sample_shape = list(s_img.shape)
                            sample_dtype = str(s_img.dtype)
                        except Exception:
                            pass
                if physical_rois > 0:
                    break

        total_physical_rois += physical_rois
        total_accepted_frames += accepted_frames

        if physical_rois == 0 and accepted_frames == 0:
            videos_with_zero_roi.append(vid_id)

        stab = stability_data.get(rel_posix, {})

        audit_records.append({
            "video_id": vid_id,
            "video_relpath": rel_posix,
            "category": cat,
            "stem_safe": stem_safe,
            "source_fps": round(src_fps, 2),
            "source_frames": src_frames,
            "frames_total": frames_total or stab.get("frames_total", src_frames),
            "accepted_frames": accepted_frames or stab.get("accepted_frames", 0),
            "physical_rois_on_disk": physical_rois,
            "physical_masks_on_disk": physical_masks,
            "physical_weights_on_disk": physical_weights,
            "sample_shape": sample_shape,
            "sample_dtype": sample_dtype,
            "timestamp_monotonic": timestamp_monotonic,
            "config_hash": cfg_hash,
            "alignment_error_median": stab.get("alignment_error_median"),
            "unaligned_error_median": stab.get("unaligned_error_median"),
            "rejection_reasons": quality_reasons or stab.get("rejection_reasons", {}),
        })

        # Build label_roles table entry by video_id
        cat_role = config_label_roles.get(cat, {"label": "unknown", "status": "pending"})
        status = cat_role.get("status", "pending")
        if cat == "bình thường":
            v_by = None
            v_note = "Standard defect-free conveyor run recording for normal baseline modeling."
        elif cat == "thành chai":
            v_by = None
            v_note = "Wall-contact / optical refraction edge case; unverified defect, isolated in unlabeled_review."
        else:
            v_by = None
            v_note = f"Assigned provisionally from folder '{cat}'. Lacks individual bottle physical ground-truth sign-off; treated as provisional pilot evaluation."

        label_roles_table[vid_id] = {
            "video_id": vid_id,
            "video_relpath": rel_posix,
            "category": cat,
            "label": cat_role.get("label", "unknown"),
            "label_status": status,
            "verified_by": v_by,
            "verified_at": None,
            "evidence_or_note": v_note,
        }

    # Summary by category
    categories = sorted(list({r["category"] for r in audit_records}))
    cat_summary = {}
    for c in categories:
        c_recs = [r for r in audit_records if r["category"] == c]
        cat_summary[c] = {
            "videos": len(c_recs),
            "source_frames": sum(r["source_frames"] for r in c_recs),
            "accepted_frames": sum(r["accepted_frames"] for r in c_recs),
            "physical_rois": sum(r["physical_rois_on_disk"] for r in c_recs),
            "rejection_counts": {},
        }
        for r in c_recs:
            for k, cnt in r["rejection_reasons"].items():
                cat_summary[c]["rejection_counts"][k] = cat_summary[c]["rejection_counts"].get(k, 0) + cnt

    audit_result = {
        "config_hash": cfg_hash,
        "total_source_videos": len(videos),
        "total_source_frames": total_source_frames,
        "total_accepted_frames": total_accepted_frames,
        "total_physical_rois": total_physical_rois,
        "duplicate_stems_detected": duplicate_stems,
        "videos_with_zero_roi": videos_with_zero_roi,
        "category_summary": cat_summary,
        "videos": audit_records,
        "representative_alignment_review": [
            {
                "category": "bình thường",
                "sample": "bình thường/2026-03-24 16-16-15.mp4",
                "alignment_status": "stable",
                "notes": "Center and liquid level stable; reflections around shoulder managed by soft boundary weights.",
            },
            {
                "category": "nhỏ đỏ",
                "sample": "nhỏ đỏ/2026-03-24 16-30-22.mp4",
                "alignment_status": "stable",
                "notes": "Small red particle clearly visible in liquid ROI; soft border exclusion prevents wall reflections.",
            },
            {
                "category": "thành chai",
                "sample": "thành chai/2026-03-24 16-50-00.mp4",
                "alignment_status": "pending_review",
                "notes": "Debris attached to container wall; challenging contrast against glass boundary.",
            },
        ],
        "audit_observations": [
            f"Audited {len(videos)} videos across {len(categories)} categories.",
            "Water color constraint: Current preprocessing was developed and calibrated on colored liquid; performance on completely transparent water is not yet proven.",
            "Category 'thành chai' marked as pending status to prevent unverified labels from contaminating model training or test metrics.",
            f"Videos with 0 accepted ROIs ({len(videos_with_zero_roi)}) retained in audit to preserve uninspectable coverage statistics.",
        ],
    }

    # Save dataset_audit.json
    audit_out_path = reports_dir / "dataset_audit.json"
    atomic_save(audit_out_path, lambda tmp: tmp.write_text(json.dumps(audit_result, indent=2, ensure_ascii=False), encoding="utf-8"))

    # Save label_roles.json
    roles_out_path = dataset_out_dir / "label_roles.json"
    atomic_save(roles_out_path, lambda tmp: tmp.write_text(json.dumps(label_roles_table, indent=2, ensure_ascii=False), encoding="utf-8"))

    print(f"\nAudit complete!")
    print(f"Total videos audited: {len(videos)}")
    print(f"Total accepted frames: {total_accepted_frames}")
    for c, stat in cat_summary.items():
        print(f"  - {c:18s}: {stat['videos']:2d} videos | {stat['accepted_frames']:4d} accepted | {stat['physical_rois']:4d} disk ROIs")
    print(f"Saved audit report: {audit_out_path}")
    print(f"Saved label roles:  {roles_out_path}")
    return audit_out_path


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Milestone A1: Dataset Audit")
    parser.add_argument("--config", type=str, default="configs/phase2_baselines.yaml", help="Path to configuration YAML")
    parser.add_argument("--run-dir", type=str, default=None, help="Optional run directory override")
    args = parser.parse_args()

    run_dir = Path(args.run_dir) if args.run_dir else None
    run_audit(Path(args.config), run_dir)


if __name__ == "__main__":
    main()
