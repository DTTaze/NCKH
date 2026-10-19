"""
Runner script for Deep Learning Foreign Object Detection (PaDiM).
Processes conveyor belt video(s), extracts JSON deliverables, and renders visual previews with Heatmap overlays.

Usage:
  python kien/run_deep_learning.py --video "D:\\Documents\\Documents\\ABKTTeam\\NCKH\\NCKH\\data\\conveyor-belt_videos\\thread\\IMG_0819.MOV" --max-frames 150
  python kien/run_deep_learning.py --train
  python kien/run_deep_learning.py --batch
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import cv2
import numpy as np
from tqdm import tqdm

from src.dl_pipeline import DeepLearningPipeline


DEFAULT_NORMAL_VIDEO = (
    r"D:\Documents\Documents\ABKTTeam\NCKH\NCKH\data\conveyor-belt_videos\normal\IMG_0858.mov"
)
DEFAULT_DATASET_DIR = (
    r"D:\Documents\Documents\ABKTTeam\NCKH\NCKH\data\conveyor-belt_videos"
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "deep_learning"
CONFIG_JSON_PATH = Path(__file__).resolve().parent / "output" / "coordinates" / "liquid_relative_config.json"
CACHE_DIR = Path(__file__).resolve().parent / "cache"


def draw_dl_overlay(
    frame: np.ndarray,
    deliverable: Dict[str, Any],
    debug_info: Dict[str, Any],
    frame_idx: int,
    anomaly_threshold: float = 12.0,
) -> np.ndarray:
    """Create rich visual overlay showing Bottle Box, Defect Box, and PaDiM Anomaly Heatmap."""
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

    # Draw Liquid ROI in cyan
    if debug_info.get("liquid_bbox") is not None:
        lx1, ly1, lx2, ly2 = debug_info["liquid_bbox"]
        cv2.rectangle(out, (lx1, ly1), (lx2, ly2), (255, 255, 0), 1)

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
    is_defect = deliverable["is_foreign_object"]
    score = deliverable.get("anomaly_score", 0.0)
    status_text = (
        f"Frame {frame_idx:04d} | Score: {score:.1f} | "
        f"{'DEFECT DETECTED' if is_defect else ('BOTTLE NORMAL' if debug_info['has_bottle'] else 'SEARCHING')}"
    )
    status_color = (0, 0, 255) if is_defect else ((0, 255, 0) if debug_info["has_bottle"] else (200, 200, 200))
    cv2.putText(out, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA)

    # Picture-in-picture of PaDiM Heatmap top-right
    if debug_info.get("anomaly_map") is not None and debug_info.get("liquid_crop") is not None:
        amap = debug_info["anomaly_map"]
        crop = debug_info["liquid_crop"]

        # Colorize heatmap
        heat_norm = np.clip(amap / (anomaly_threshold * 1.5), 0.0, 1.0)
        heat_color = cv2.applyColorMap((heat_norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay_crop = cv2.addWeighted(crop, 0.60, heat_color, 0.40, 0)

        pip_w, pip_h = 180, 240
        pip_img = cv2.resize(overlay_crop, (pip_w, pip_h))

        # Insert PIP top-right
        rx2, ry1 = w - 20, 20
        rx1, ry2 = rx2 - pip_w, ry1 + pip_h
        out[ry1:ry2, rx1:rx2] = pip_img
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), (255, 255, 255), 2)
        cv2.putText(out, "PaDiM Heatmap", (rx1 + 5, ry1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return out


def train_padim_model(pipeline: DeepLearningPipeline, normal_video_path: Path):
    """Train PaDiM model from normal video frames."""
    liquid_norm_mp4 = Path(__file__).resolve().parent / "output" / "liquid_tracked_mp4" / "normal" / "IMG_0858_liquid_tracked.mp4"
    if liquid_norm_mp4.exists():
        print(f"-> Thu thập mẫu từ: {liquid_norm_mp4}")
        cap = cv2.VideoCapture(str(liquid_norm_mp4))
        frames = []
        step = 4
        idx = 0
        while True:
            ok, f = cap.read()
            if not ok: break
            if idx % step == 0: frames.append(f)
            idx += 1
        cap.release()
    else:
        print(f"-> Trích xuất trực tiếp từ video gốc: {normal_video_path}")
        cap = cv2.VideoCapture(str(normal_video_path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        skip = int(round(fps * 3.0))
        cap.set(cv2.CAP_PROP_POS_FRAMES, skip)
        frames = []
        for _ in range(60):
            ok, f = cap.read()
            if not ok: break
            frames.append(f)
        cap.release()

    pipeline.train_on_liquid_images(frames)
    print("-> Đã huấn luyện PaDiM thành công!")


def process_video(
    video_path: Path,
    pipeline: DeepLearningPipeline,
    roi_config: Dict[str, Any],
    output_dir: Path,
    max_frames: Optional[int] = None,
    save_video: bool = True,
):
    video_stem = video_path.stem
    category = video_path.parent.name
    dest_dir = output_dir / f"{category}_{video_stem}"
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=======================================================")
    print(f"PROCESSING DEEP LEARNING (PaDiM): {category}/{video_path.name}")
    print(f"=======================================================")

    pipeline.setup_video_detector(video_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Error: Cannot open video {video_path}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    skip_threshold = int(round(fps * 1.0))

    if max_frames:
        total_frames = min(total_frames, max_frames)

    writer = None
    if save_video:
        out_video_path = dest_dir / f"{video_stem}_dl_preview.mp4"
        writer = cv2.VideoWriter(
            str(out_video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            min(fps, 30.0),
            (w, h),
        )

    json_deliverables = []
    defect_frames = 0
    t0 = time.time()

    for f_idx in tqdm(range(total_frames), desc="Running PaDiM"):
        ok, frame = cap.read()
        if not ok:
            break

        skip = (f_idx < skip_threshold)
        deliverable, debug = pipeline.process_frame(
            frame=frame,
            liquid_rel_config=roi_config.get("relative", {}),
            frame_idx=f_idx,
            skip_initial=skip,
        )

        json_deliverables.append({
            "frame_idx": f_idx,
            "deliverable": deliverable,
        })

        if deliverable["is_foreign_object"]:
            defect_frames += 1

        if writer is not None:
            overlay = draw_dl_overlay(frame, deliverable, debug, f_idx, pipeline.anomaly_threshold)
            writer.write(overlay)

    cap.release()
    if writer is not None:
        writer.release()

    elapsed = time.time() - t0
    fps_proc = total_frames / max(0.001, elapsed)

    # Save deliverable JSON
    json_path = dest_dir / f"{video_stem}_deliverables.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "video": str(video_path),
                "total_frames_processed": total_frames,
                "defect_frames_detected": defect_frames,
                "is_foreign_object_detected": (defect_frames > 0),
                "processing_fps": round(fps_proc, 1),
                "latency_ms_per_frame": round((1000.0 / fps_proc), 1),
                "anomaly_threshold": pipeline.anomaly_threshold,
                "deliverables": json_deliverables,
            },
            f,
            indent=2,
        )

    print(f"-> Completed in {elapsed:.2f}s ({fps_proc:.1f} FPS, {1000.0/fps_proc:.1f} ms/frame)")
    print(f"-> Result: {'DEFECT DETECTED' if defect_frames > 0 else 'NORMAL'}")
    print(f"-> Deliverables JSON: {json_path}")


def main():
    parser = argparse.ArgumentParser(description="Deep Learning Anomaly Detection (PaDiM)")
    parser.add_argument("--video", type=str, help="Đường dẫn file video cụ thể")
    parser.add_argument("--batch", action="store_true", help="Chạy batch trên toàn bộ dataset đã config")
    parser.add_argument("--train", action="store_true", help="Huấn luyện và lưu PaDiM stats")
    parser.add_argument("--max-frames", type=int, default=120, help="Số frame tối đa để kiểm tra nhanh")
    args = parser.parse_args()

    pipeline = DeepLearningPipeline(device="cpu", anomaly_threshold=12.0)

    stats_cache = CACHE_DIR / "padim_normal_stats.pt"
    if args.train or not stats_cache.exists():
        train_padim_model(pipeline, Path(DEFAULT_NORMAL_VIDEO))
    else:
        pipeline.load_model(stats_cache)

    if args.train and not args.video and not args.batch:
        return

    # Load ROI configs
    if not CONFIG_JSON_PATH.exists():
        print(f"Chưa có file cấu hình {CONFIG_JSON_PATH}")
        return

    with open(CONFIG_JSON_PATH, "r", encoding="utf-8") as f:
        all_configs = json.load(f)

    if args.video:
        vpath = Path(args.video).resolve()
        # Find matching config
        matched_cfg = None
        for k, cfg in all_configs.items():
            if Path(k).name.lower() == vpath.name.lower():
                matched_cfg = cfg
                break
        if not matched_cfg:
            matched_cfg = list(all_configs.values())[0]
        process_video(vpath, pipeline, matched_cfg, DEFAULT_OUTPUT_DIR, max_frames=args.max_frames)
    elif args.batch:
        for rel_k, cfg in all_configs.items():
            vpath = Path(DEFAULT_DATASET_DIR) / Path(rel_k)
            if vpath.exists():
                process_video(vpath, pipeline, cfg, DEFAULT_OUTPUT_DIR, max_frames=args.max_frames)


if __name__ == "__main__":
    main()
