"""
Pipeline bám vết và phân tích động học dị vật từ video đầu vào:
Đọc video -> Xử lý frame bằng BottleMotionTracker -> Xuất video HUD -> Xuất CSV và Đồ thị 300 DPI.
"""

import os
import cv2
import yaml
import argparse
import pandas as pd
from collections import deque
from src.models.motion_tracker import BottleMotionTracker
from src.utils.visualizer import render_hud_frame, plot_trajectory_and_speed
from src.utils.logger import setup_logger

def run_motion_tracking(config_path="configs/motion_tracking.yaml"):
    logger = setup_logger(name="MotionTracking")
    
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    video_cfg = cfg.get("video", {})
    bg_cfg = cfg.get("background_subtraction", {})
    track_cfg = cfg.get("tracking", {})
    out_cfg = cfg.get("output", {})

    input_path = video_cfg.get("input_path")
    output_video_path = video_cfg.get("output_video_path")
    csv_path = out_cfg.get("csv_trajectory_path")
    plots_dir = out_cfg.get("plots_dir", "experiments/results/plots")

    os.makedirs(os.path.dirname(output_video_path), exist_ok=True)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    logger.info(f"Bắt đầu phân tích video: {input_path}")
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        logger.error(f"Không thể mở video tại đường dẫn: {input_path}")
        return

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tracker = BottleMotionTracker(
        history=bg_cfg.get("history", 500),
        var_threshold=bg_cfg.get("var_threshold", 25),
        min_area=track_cfg.get("min_area", 40),
        max_area=track_cfg.get("max_area", 5000),
        metric_scale=track_cfg.get("metric_scale", 0.05)
    )

    playback_fps = video_cfg.get("playback_fps")
    slowdown_factor = float(video_cfg.get("slowdown_factor", 1.0))
    if playback_fps:
        out_fps = int(playback_fps)
    elif slowdown_factor > 1.0:
        out_fps = max(1, int(round(fps / slowdown_factor)))
    else:
        out_fps = fps

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(output_video_path, fourcc, out_fps, (width, height))


    trail_queue = deque(maxlen=track_cfg.get("trail_length", 60))
    trajectory_data = []

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        res = tracker.process_frame(frame, frame_idx=frame_idx, fps=fps)
        centroid = res["centroid"]
        box = res["bounding_box"]
        speed = res["speed_mm_s"]

        if centroid is not None:
            trail_queue.append(centroid)
            trajectory_data.append({
                "frame_idx": frame_idx,
                "timestamp_sec": frame_idx / fps,
                "centroid_x": centroid[0],
                "centroid_y": centroid[1],
                "speed_mm_s": speed
            })
        else:
            trajectory_data.append({
                "frame_idx": frame_idx,
                "timestamp_sec": frame_idx / fps,
                "centroid_x": None,
                "centroid_y": None,
                "speed_mm_s": 0.0
            })

        hud_frame = render_hud_frame(frame, box, centroid, speed, frame_idx, list(trail_queue))
        out_writer.write(hud_frame)
        frame_idx += 1

    cap.release()
    out_writer.release()
    logger.info(f"Hoàn thành render video HUD tại: {output_video_path}")

    # Xuất CSV và Đồ thị
    df_traj = pd.DataFrame(trajectory_data)
    df_traj.to_csv(csv_path, index=False)
    logger.info(f"Đã lưu bảng quỹ đạo tại: {csv_path}")

    plot_path = os.path.join(plots_dir, "trajectory_motion_analysis_300dpi.png")
    plot_trajectory_and_speed(df_traj, save_path=plot_path)
    logger.info(f"Đã xuất đồ thị 300 DPI tại: {plot_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/motion_tracking.yaml", help="Path to config YAML")
    args = parser.parse_args()
    run_motion_tracking(args.config)
