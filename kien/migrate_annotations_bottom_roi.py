#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Migrate existing frame labels to a new Phase 1 ROI config.

Usage from NCKH/kien:
  python migrate_annotations_bottom_roi.py \
      --config output/phase1_roi_bottom16_v1/reports/phase1_config.json \
      --source annotations --target annotations_bottom16

Requires the project's original annotate_frames.py alongside this script.
Never changes old annotations. It reprocesses annotated videos through the
annotator's Phase 1 preprocessing so cached geometry and quality gate match.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
from dataclasses import asdict
from pathlib import Path

import annotate_frames as af


def list_annotation_files(root: Path):
    for path in sorted(root.rglob("*.json")):
        if "_cache" in path.parts:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and isinstance(data.get("source_video"), dict) and isinstance(data.get("frames"), list):
            yield path, data


def main() -> None:
    parser = argparse.ArgumentParser(description="Copy frame labels to a changed Liquid ROI without relabeling from scratch")
    parser.add_argument("--dataset", type=Path, default=Path("data"))
    parser.add_argument("--source", type=Path, default=Path("annotations"))
    parser.add_argument("--target", type=Path, default=Path("annotations_bottom16"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--allow-mtime-only-change", action="store_true",
        help=("Chỉ bỏ qua chênh lệch thời gian sửa file (mtime_ns) khi "
              "đường dẫn tương đối và kích thước video vẫn khớp. "
              "Chỉ dùng sau khi tự xác nhận đây là cùng video gốc."),
    )
    parser.add_argument(
        "--check-only", action="store_true",
        help="Chỉ kiểm tra video/annotation; không tạo lại cache hay chuyển nhãn.",
    )
    args = parser.parse_args()

    dataset, src, dst, config_path = (p.resolve() for p in (args.dataset, args.source, args.target, args.config))
    if not config_path.is_file():
        parser.error(f"Missing Phase 1 config: {config_path}")
    if not dataset.is_dir() or not src.is_dir():
        parser.error("Both dataset and original annotations folders must exist")
    if src == dst or src in dst.parents or dst in src.parents:
        parser.error("The source and target annotation folders must be distinct and non-nested")
    if not args.check_only and dst.exists() and any(dst.iterdir()):
        parser.error(f"Target is not empty: {dst}. Choose a fresh target to prevent overwrites")

    cfg = af.load_config(config_path)
    fingerprint = af.config_fingerprint(cfg)
    records = list(list_annotation_files(src))
    if not records:
        parser.error(f"No recognized label JSON files found in {src}")

    # Reject multiple versions per video: otherwise we'd silently lose labels.
    by_video = {}
    for path, document in records:
        relative = document["source_video"].get("relative_path")
        if not isinstance(relative, str) or not relative:
            parser.error(f"Missing source_video.relative_path in {path}")
        if relative in by_video:
            parser.error(
                f"Multiple annotation JSON files for {relative}:\n"
                f" - {by_video[relative][0]}\n - {path}\n"
                "Move older versions out of --source or merge their labels first."
            )
        by_video[relative] = (path, document)

    # Validate ALL videos before preprocessing. Never silently ignore changed files.
    # Older annotation JSONs store metadata, not a cryptographic hash of the original
    # video, so equal file size is NOT proof that the video content is identical.
    hard_errors = []
    mtime_warnings = []
    for relative, (path, doc) in by_video.items():
        video = (dataset / relative).resolve()
        if dataset not in video.parents or not video.is_file():
            hard_errors.append(f"Video missing or outside dataset: {relative} (from {path})")
            continue
        current = af.video_info(video, dataset)
        old = doc["source_video"]
        if old.get("relative_path") != current.get("relative_path"):
            hard_errors.append(
                f"PATH CHANGED: {relative}\n"
                f"  annotated={old.get('relative_path')!r}\n"
                f"  current  ={current.get('relative_path')!r}"
            )
        if old.get("file_size_bytes") != current.get("file_size_bytes"):
            hard_errors.append(
                f"SIZE CHANGED: {relative}\n"
                f"  annotated={old.get('file_size_bytes')!r} bytes\n"
                f"  current  ={current.get('file_size_bytes')!r} bytes"
            )
        # Video properties must still describe the same frames the labels refer to.
        for key in ("width", "height", "frame_count_reported"):
            if key in old and old[key] != current.get(key):
                hard_errors.append(
                    f"VIDEO PROPERTY CHANGED: {relative}, {key}: "
                    f"annotated={old[key]!r}, current={current.get(key)!r}"
                )
        if "fps_nominal" in old and abs(float(old["fps_nominal"]) - float(current.get("fps_nominal") or 0)) > 0.001:
            hard_errors.append(
                f"VIDEO FPS CHANGED: {relative}: "
                f"annotated={old['fps_nominal']!r}, current={current.get('fps_nominal')!r}"
            )
        if old.get("mtime_ns") != current.get("mtime_ns"):
            mtime_warnings.append(
                f"MTIME CHANGED: {relative}\n"
                f"  annotated={old.get('mtime_ns')!r}\n"
                f"  current  ={current.get('mtime_ns')!r}"
            )

    if hard_errors:
        parser.error(
            "\n".join(hard_errors) +
            "\nVideo path/size mismatch. STOP: do not bypass without checking video identity."
        )
    if mtime_warnings:
        print("\n".join(mtime_warnings), flush=True)
        print(
            f"\n{len(mtime_warnings)} video(s) have changed file modification time. "
            "Matching sizes are NOT a proof of identical content.",
            flush=True,
        )
        if not args.allow_mtime_only_change and not args.check_only:
            parser.error(
                "Only mtime differs. Verify the videos are the originals, then "
                "re-run with --allow-mtime-only-change. "
                "Alternatively use --check-only to inspect the mismatch."
            )
        if args.allow_mtime_only_change:
            print("Continuing ONLY because --allow-mtime-only-change was explicitly set.")

    if args.check_only:
        print(f"CHECK COMPLETED: {len(by_video)} labeled videos; no files were modified.")
        return

    print(f"Found {len(by_video)} labeled videos; new bottom_exclusion_ratio={cfg.bottom_exclusion_ratio}")
    print(f"New config fingerprint: {fingerprint[:16]}")
    print(f"Old JSONs: {src}\nNew JSONs + cache: {dst}\n")
    dst.mkdir(parents=True, exist_ok=True)
    totals = {"labels": 0, "positive": 0, "deselected_new_quality": 0}
    for num, (relative, (old_path, doc)) in enumerate(by_video.items(), start=1):
        video = (dataset / relative).resolve()
        print(f"[{num}/{len(by_video)}] Rebuilding config-matched metadata for {relative}", flush=True)
        frame_metadata, new_video_info = af.scan_video(
            video, dataset, dst, cfg, threading.Event(), queue.Queue(), force=False
        )
        by_idx = {int(rec["frame_idx"]): rec for rec in frame_metadata}
        updated = []
        deselected = 0
        for old_frame in doc["frames"]:
            idx = int(old_frame["frame_idx"])
            if idx not in by_idx:
                raise RuntimeError(f"Old annotated frame {idx} not in new metadata: {relative}")
            meta = by_idx[idx]
            label = old_frame.get("label")
            good = bool(meta.get("quality_ok"))
            old_selected = bool(old_frame.get("selected"))
            old_override = bool(old_frame.get("quality_gate_override"))
            selected = bool(old_selected and label in (0, 1) and (good or old_override))
            if old_selected and not selected:
                deselected += 1

            item = dict(old_frame)
            item.update({
                "timestamp_ms": meta.get("timestamp_ms"),
                "selected": selected,
                "quality_ok": good,
                "quality_gate_override": bool(selected and not good),
                "quality_reasons": meta.get("quality_reasons", []),
                "bottle_bbox_xywh": meta.get("bottle_bbox"),
                "smoothed_center": meta.get("smoothed_center"),
                "smoothed_angle_deg": meta.get("smoothed_angle_deg"),
                "smoothed_width": meta.get("smoothed_width"),
                "smoothed_height": meta.get("smoothed_height"),
                "rotation_matrix": meta.get("rotation_matrix"),
                "liquid_level_y": meta.get("liquid_level_y"),
                "valid_area_ratio": meta.get("valid_area_ratio"),
            })
            updated.append(item)

        changed = dict(doc)
        changed.update({
            "source_video": new_video_info,
            "preprocess_config": asdict(cfg),
            "preprocess_config_hash": fingerprint,
            "preprocess_source_hash": af.PIPELINE_SOURCE_HASH,
            "cache_jsonl_relative": af.cache_path(video, dataset, dst, cfg).relative_to(dst).as_posix(),
            "updated_at_utc": af.utc_now(),
            "frames": sorted(updated, key=lambda f: int(f["frame_idx"])),
        })
        out_path = af.annotation_path(video, dataset, dst, cfg)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            raise FileExistsError(f"Refusing to overwrite annotation: {out_path}")
        out_path.write_text(json.dumps(changed, ensure_ascii=False, indent=2), encoding="utf-8")
        positives = sum(x.get("label") == 1 for x in updated)
        totals["labels"] += len(updated)
        totals["positive"] += positives
        totals["deselected_new_quality"] += deselected
        print(f"  -> {out_path.relative_to(dst)} | {len(updated)} labels ({positives} positives), {deselected} deselected")

    print("\nMIGRATION COMPLETED. Original labels were NOT modified.")
    print(json.dumps(totals, indent=2))
    print("REQUIRED: Visually review positive frames near the old bottom cutoff using the new config.")
    print(f"Review via: python annotate_frames.py --config \"{config_path}\" --annotations \"{dst}\"")
    print("Only after review, replace project annotations with the new directory for Phase 3.")


if __name__ == "__main__":
    main()
