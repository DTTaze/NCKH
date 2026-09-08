"""Create visual previews for optical-flow motion anomaly residuals."""

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from src.models.frame_diff import OpticalFlowMotionAnomalyDetector


def read_frames(video_path: str, max_frames: int, resize_width: int) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")
    frames = []
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if resize_width > 0 and frame.shape[1] != resize_width:
            height = round(frame.shape[0] * resize_width / frame.shape[1])
            frame = cv2.resize(frame, (resize_width, height))
        frames.append(frame)
    cap.release()
    if len(frames) < 2:
        raise ValueError(f"Video needs at least two readable frames: {video_path}")
    return frames


def colorize(array: np.ndarray) -> np.ndarray:
    image = cv2.normalize(array, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(image, cv2.COLORMAP_TURBO)


def label(image: np.ndarray, text: str) -> np.ndarray:
    out = image.copy()
    cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(out, text, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def best_result(frames: List[np.ndarray], detector: OpticalFlowMotionAnomalyDetector):
    best = None
    for index in range(1, len(frames)):
        result = detector.process_pair(frames[index], frames[index - 1])
        if best is None or result["metrics"]["max_motion_residual"] > best[1]["metrics"]["max_motion_residual"]:
            best = (index, result, frames[index])
    return best


def save_preview(output_path: Path, frame_index: int, result: dict, frame: np.ndarray) -> None:
    frame_view = label(frame, f"Input frame {frame_index}")
    magnitude = label(colorize(result["flow_magnitude"]), "Flow magnitude F_t")
    residual = label(colorize(result["motion_residual"]), "Motion residual |F_t - F_normal|")
    mask = label(cv2.cvtColor(result["motion_anomaly_mask"], cv2.COLOR_GRAY2BGR), "Motion anomaly mask")
    preview = np.vstack((np.hstack((frame_view, magnitude)), np.hstack((residual, mask))))
    cv2.imwrite(str(output_path), preview)


def main() -> None:
    parser = argparse.ArgumentParser(description="Preview optical-flow motion anomaly maps")
    parser.add_argument("--normal-video", required=True)
    parser.add_argument("--anomaly-video", required=True)
    parser.add_argument("--output-dir", default="experiments/results/motion_anomaly_preview")
    parser.add_argument("--frames", type=int, default=45)
    parser.add_argument("--resize-width", type=int, default=640)
    parser.add_argument("--threshold", type=float, default=1.0)
    args = parser.parse_args()

    normal_frames = read_frames(args.normal_video, args.frames, args.resize_width)
    anomaly_frames = read_frames(args.anomaly_video, args.frames, args.resize_width)
    detector = OpticalFlowMotionAnomalyDetector(anomaly_threshold=args.threshold)
    normal_pairs: List[Tuple[np.ndarray, np.ndarray]] = list(zip(normal_frames[1:], normal_frames[:-1]))
    detector.fit_normal_flow(normal_pairs)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, frames in (("normal", normal_frames), ("anomaly", anomaly_frames)):
        frame_index, result, frame = best_result(frames, detector)
        save_preview(output_dir / f"{name}_motion_anomaly_preview.png", frame_index, result, frame)
        summary[name] = {"frame_index": frame_index, **result["metrics"]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
