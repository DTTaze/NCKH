"""
Runner script for Foreign Object Detection Baseline.
Processes conveyor belt video(s), extracts JSON deliverables, and renders visual previews.

Usage examples:
  python kien/run_baseline.py --video "D:\\Documents\\Documents\\ABKTTeam\\NCKH\\NCKH\\data\\conveyor-belt_videos\\thread\\IMG_0819.MOV" --max-seconds 5
  python kien/run_baseline.py --batch
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, List
import cv2
import numpy as np
from tqdm import tqdm

from src.pipeline import BaselinePipeline


DEFAULT_NORMAL_VIDEO = (
    r"D:\Documents\Documents\ABKTTeam\NCKH\NCKH\data\conveyor-belt_videos\normal\IMG_0858.mov"
)
DEFAULT_DATASET_DIR = (
    r"D:\Documents\Documents\ABKTTeam\NCKH\NCKH\data\conveyor-belt_videos"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output"


def draw_visual_overlay(
    frame: np.ndarray,
    deliverable: Dict[str, Any],
    debug_info: Dict[str, Any],
    frame_idx: int,
) -> np.ndarray:
    """Create rich visual overlay showing Bottle BBox, Defect BBox, and Anomaly Diff Map."""
    out = frame.copy()
    h, w = out.shape[:2]

    # Draw bottle bbox in green
    if debug_info["has_bottle"] and debug_info["bottle_bbox"] is not None:
        bx, by, bw, bh = debug_info["bottle_bbox"]
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        cv2.putText(
            out,
            "BOTTLE",
            (bx, max(24, by - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    # Draw defect bbox in red (if confirmed)
    if deliverable["is_foreign_object"] and deliverable["bbox"] is not None:
        dx1, dy1, dx2, dy2 = deliverable["bbox"]
        conf = deliverable["confidence"]
        cv2.rectangle(out, (dx1, dy1), (dx2, dy2), (0, 0, 255), 3)
        cv2.putText(
            out,
            f"FOREIGN OBJECT ({conf:.2f})",
            (dx1, max(24, dy1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    # Status banner top-left
    status_text = (
        f"Frame {frame_idx:04d} | "
        f"{'DEFECT DETECTED' if deliverable['is_foreign_object'] else ('BOTTLE NORMAL' if debug_info['has_bottle'] else 'SEARCHING')}"
    )
    status_color = (
        (0, 0, 255)
        if deliverable["is_foreign_object"]
        else ((0, 255, 0) if debug_info["has_bottle"] else (200, 200, 200))
    )
    cv2.putText(
        out,
        status_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        status_color,
        2,
        cv2.LINE_AA,
    )

    # Picture-in-picture of aligned anomaly map top-right
    if debug_info.get("anomaly_map") is not None and debug_info.get("aligned_bottle") is not None:
        pip_size = 180
        pip_diff = cv2.cvtColor(debug_info["anomaly_map"], cv2.COLOR_GRAY2BGR)
        pip_diff = cv2.resize(pip_diff, (pip_size, pip_size))
        pip_aligned = cv2.resize(debug_info["aligned_bottle"], (pip_size, pip_size))

        # Border and insert
        margin = 15
        out[margin : margin + pip_size, w - pip_size - margin : w - margin] = pip_diff
        cv2.rectangle(
            out,
            (w - pip_size - margin, margin),
            (w - margin, margin + pip_size),
            (255, 255, 255),
            1,
        )
        cv2.putText(
            out,
            "Anomaly Map",
            (w - pip_size - margin + 5, margin + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Aligned bottle underneath
        y_offset = margin + pip_size + 10
        out[y_offset : y_offset + pip_size, w - pip_size - margin : w - margin] = pip_aligned
        cv2.rectangle(
            out,
            (w - pip_size - margin, y_offset),
            (w - margin, y_offset + pip_size),
            (255, 255, 255),
            1,
        )
        cv2.putText(
            out,
            "Aligned ROI",
            (w - pip_size - margin + 5, y_offset + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return out


def process_single_video(
    video_path: Path,
    pipeline: BaselinePipeline,
    output_dir: Path,
    max_seconds: Optional[float] = None,
    save_preview: bool = True,
) -> Dict[str, Any]:
    """Process a single video through the baseline pipeline and write outputs."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    max_frames = total_frames
    if max_seconds is not None and max_seconds > 0:
        max_frames = min(total_frames, int(fps * max_seconds))

    pipeline.setup_video(video_path)

    # Output paths
    rel_name = f"{video_path.parent.name}_{video_path.stem}"
    video_out_dir = output_dir / rel_name
    video_out_dir.mkdir(parents=True, exist_ok=True)

    json_path = video_out_dir / "deliverables.json"
    summary_path = video_out_dir / "summary.json"
    preview_path = video_out_dir / f"{video_path.stem}_baseline_preview.mp4"

    writer = None
    if save_preview:
        preview_scale = 0.5 if w > 1200 else 1.0
        pw, ph = int(w * preview_scale), int(h * preview_scale)
        pw, ph = pw - pw % 2, ph - ph % 2
        writer = cv2.VideoWriter(
            str(preview_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (pw, ph),
        )

    frame_deliverables: List[Dict[str, Any]] = []
    bottle_frames = 0
    defect_frames = 0
    max_confidence = 0.0
    sample_annotated = None

    t0 = time.time()
    for frame_idx in tqdm(range(max_frames), desc=f"Processing {video_path.name}", unit="frame", leave=False):
        ok, frame = cap.read()
        if not ok:
            break

        deliverable, debug_info = pipeline.process_frame(frame, frame_idx)

        record = {
            "frame": frame_idx,
            "has_bottle": debug_info["has_bottle"],
            "is_foreign_object": deliverable["is_foreign_object"],
            "confidence": deliverable["confidence"],
            "bbox": deliverable["bbox"],
        }
        frame_deliverables.append(record)

        if debug_info["has_bottle"]:
            bottle_frames += 1

        if deliverable["is_foreign_object"]:
            defect_frames += 1
            if deliverable["confidence"] > max_confidence:
                max_confidence = deliverable["confidence"]

        if writer is not None or sample_annotated is None:
            annotated = draw_visual_overlay(frame, deliverable, debug_info, frame_idx)
            if deliverable["is_foreign_object"] and sample_annotated is None:
                sample_annotated = annotated
            if writer is not None:
                if (pw, ph) != (w, h):
                    annotated_resized = cv2.resize(annotated, (pw, ph), interpolation=cv2.INTER_AREA)
                    writer.write(annotated_resized)
                else:
                    writer.write(annotated)

    cap.release()
    if writer is not None:
        writer.release()

    elapsed = time.time() - t0
    processed_count = len(frame_deliverables)
    avg_fps = round(processed_count / elapsed, 2) if elapsed > 0 else 0.0
    latency_ms = round((elapsed / max(1, processed_count)) * 1000, 2)

    # Save deliverable frames
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(frame_deliverables, f, indent=2)

    # Save high-confidence sample snapshot
    if sample_annotated is not None:
        snapshot_path = video_out_dir / "detected_defect_snapshot.jpg"
        cv2.imwrite(str(snapshot_path), sample_annotated)

    video_summary = {
        "video": str(video_path),
        "total_frames": total_frames,
        "processed_frames": processed_count,
        "bottle_detected_frames": bottle_frames,
        "foreign_object_detected_frames": defect_frames,
        "is_foreign_object": defect_frames >= pipeline.tracker.min_consecutive_frames,
        "max_confidence": max_confidence,
        "elapsed_seconds": round(elapsed, 2),
        "fps": avg_fps,
        "latency_ms_per_frame": latency_ms,
        "deliverables_json": str(json_path),
        "preview_video": str(preview_path) if save_preview else None,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(video_summary, f, indent=2)

    return video_summary


def main():
    parser = argparse.ArgumentParser(description="Baseline Foreign Object Detection Pipeline")
    parser.add_argument(
        "--video",
        type=str,
        default=None,
        help="Path to specific MOV/MP4 video file to evaluate",
    )
    parser.add_argument(
        "--normal-video",
        type=str,
        default=DEFAULT_NORMAL_VIDEO,
        help="Path to normal reference video for template creation",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        default=DEFAULT_DATASET_DIR,
        help="Dataset root directory containing videos",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Output directory for JSON deliverables and previews",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=None,
        help="Max video duration (seconds) to process (for quick test)",
    )
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Run batch evaluation on all videos in dataset",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Disable MP4 preview generation",
    )

    args = parser.parse_args()

    normal_video = Path(args.normal_video).resolve()
    if not normal_video.exists():
        raise FileNotFoundError(f"Normal template video not found: {normal_video}")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Initializing Baseline Pipeline using normal reference: {normal_video.name}")
    pipeline = BaselinePipeline(normal_video_path=normal_video)

    videos_to_process: List[Path] = []
    if args.video:
        p = Path(args.video).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Specified video not found: {p}")
        videos_to_process.append(p)
    elif args.batch:
        dataset_path = Path(args.dataset_dir).resolve()
        videos_to_process = sorted(
            [p for p in dataset_path.rglob("*") if p.is_file() and p.suffix.lower() in [".mov", ".mp4"]]
        )
    else:
        # Default test: test thread video
        default_test = (
            Path(args.dataset_dir) / "thread" / "IMG_0819.MOV"
        ).resolve()
        if default_test.exists():
            videos_to_process.append(default_test)
        else:
            dataset_path = Path(args.dataset_dir).resolve()
            videos_to_process = sorted(
                [p for p in dataset_path.rglob("*") if p.is_file() and p.suffix.lower() in [".mov", ".mp4"]]
            )[:2]

    print(f"Total videos to evaluate: {len(videos_to_process)}")
    summaries = []

    for vpath in videos_to_process:
        print(f"\nEvaluating: {vpath.relative_to(Path(args.dataset_dir)) if Path(args.dataset_dir) in vpath.parents else vpath.name}")
        summary = process_single_video(
            video_path=vpath,
            pipeline=pipeline,
            output_dir=output_dir,
            max_seconds=args.max_seconds,
            save_preview=not args.no_preview,
        )
        summaries.append(summary)
        print(
            f" -> Result: {'DEFECT' if summary['is_foreign_object'] else 'NORMAL'} | "
            f"FPS: {summary['fps']} | Latency: {summary['latency_ms_per_frame']}ms | "
            f"Defect frames: {summary['foreign_object_detected_frames']}/{summary['processed_frames']}"
        )

    # Save overall summary
    batch_summary_file = output_dir / "batch_summary.json"
    with open(batch_summary_file, "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print(f"\nAll evaluations finished. Output saved to: {output_dir}")


if __name__ == "__main__":
    main()
