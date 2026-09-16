"""
Pipeline thực thi phát hiện dị vật bằng Optical Flow & Motion Residual.

Quy trình:
1. Registered frames (data/crop_regions)
       ↓
2. Optical Flow (Farneback)
       ↓
3. Flow magnitude (||F_t||)
       ↓
4. Motion residual (R_t = ||F_t - F_normal||)
       ↓
5. Motion anomaly map
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np

from src.data.crop_loader import read_registered_frames
from src.models.optical_flow import OpticalFlowAnomalyDetector


def colorize_map(
    array: np.ndarray,
    colormap: int = cv2.COLORMAP_TURBO,
    vmax: Optional[float] = None,
) -> np.ndarray:
    """Chuyển mảng số thực 2D sang ảnh màu heatmap."""
    if vmax is not None and vmax > 0:
        norm = np.clip(array / vmax * 255.0, 0, 255).astype(np.uint8)
    else:
        norm = cv2.normalize(array, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return cv2.applyColorMap(norm, colormap)


def put_header(
    image: np.ndarray,
    text: str,
    color: Tuple[int, int, int] = (255, 255, 255),
    bg_color: Tuple[int, int, int] = (20, 20, 20),
) -> np.ndarray:
    """Thêm thanh tiêu đề hiển thị tên bước pipeline."""
    out = image.copy()
    h, w = out.shape[:2]
    bar_h = 32
    # Vẽ nền banner mờ phía trên
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), bg_color, -1)
    cv2.addWeighted(overlay, 0.7, out, 0.3, 0, out)
    cv2.putText(
        out, text, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
    )
    return out


def create_quad_view(
    frame: np.ndarray,
    flow_mag: np.ndarray,
    residual: np.ndarray,
    anomaly_map: np.ndarray,
    heatmap: np.ndarray,
    blobs: List[Dict[str, Any]],
    frame_idx: int,
    video_tag: str,
) -> np.ndarray:
    """
    Tạo khung nhìn tứ phân vị (2x2 Quad View) minh họa trực quan toàn bộ pipeline:
    [1. Registered Frame (data/crop_regions) | 2. Flow Magnitude ||F_t||]
    [3. Motion Residual R_t = ||F_t-F_normal|| | 4. Motion Anomaly Map & Detections]
    """
    # 1. Registered Frame
    p1 = frame.copy()
    p1 = put_header(p1, f"1. Registered Frame ({video_tag} #{frame_idx})")

    # 2. Flow Magnitude
    p2 = colorize_map(flow_mag, cv2.COLORMAP_TURBO)
    p2 = put_header(p2, f"2. Flow Magnitude ||F_t|| (max: {np.max(flow_mag):.2f})")

    # 3. Motion Residual
    p3 = colorize_map(residual, cv2.COLORMAP_TURBO)
    p3 = put_header(p3, f"3. Residual R_t = ||F_t - F_normal|| (max: {np.max(residual):.2f})")

    # 4. Motion Anomaly Map & Overlay
    # Trộn heatmap bán trong suốt lên registered frame
    overlay = cv2.addWeighted(frame, 0.6, heatmap, 0.4, 0)
    # Vẽ bounding box các đốm dị vật phát hiện được
    for b in blobs:
        bx, by, bw, bh = b["bbox"]
        cx, cy = int(b["centroid"][0]), int(b["centroid"][1])
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
        cv2.circle(overlay, (cx, cy), 3, (0, 255, 255), -1)
        lbl = f"D={b['max_residual']:.2f}, A={b['area']}"
        cv2.putText(
            overlay, lbl, (bx, max(15, by - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA
        )

    p4 = put_header(overlay, f"4. Anomaly Map & Blobs (n={len(blobs)})")

    # Ghép 2x2
    top_row = np.hstack((p1, p2))
    bot_row = np.hstack((p3, p4))
    quad = np.vstack((top_row, bot_row))
    return quad


def run_pipeline_on_video(
    detector: OpticalFlowAnomalyDetector,
    video_path: str,
    crop_config_path: Optional[str],
    video_tag: str,
    output_dir: Path,
    max_frames: int = 90,
    target_size: Tuple[int, int] = (360, 720),
    save_video: bool = True,
) -> Dict[str, Any]:
    """Chạy toàn bộ pipeline trên một video."""
    print(f"\n[Pipeline] Đang nạp Registered frames cho {video_tag}: {video_path}")
    frames, meta = read_registered_frames(
        video_path=video_path,
        crop_config_path=crop_config_path,
        max_frames=max_frames,
        target_size=target_size,
    )
    print(f" -> Đã trích xuất {len(frames)} registered frames (size: {frames[0].shape})")

    video_writer = None
    output_video_path = output_dir / f"{video_tag}_{Path(video_path).stem}_anomaly_vis.mp4"
    quad_shape = None

    frame_metrics: List[Dict[str, Any]] = []
    max_residual_val = -1.0
    best_quad = None
    best_frame_idx = -1
    best_result = None

    for idx in range(1, len(frames)):
        curr = frames[idx]
        prev = frames[idx - 1]

        res = detector.process_pair(curr, prev)
        m = res["metrics"]
        m["frame_idx"] = idx
        frame_metrics.append(m)

        quad = create_quad_view(
            frame=curr,
            flow_mag=res["flow_magnitude"],
            residual=res["motion_residual"],
            anomaly_map=res["motion_anomaly_map"],
            heatmap=res["heatmap"],
            blobs=res["blobs"],
            frame_idx=idx,
            video_tag=video_tag,
        )

        if m["max_motion_residual"] > max_residual_val:
            max_residual_val = m["max_motion_residual"]
            best_quad = quad
            best_frame_idx = idx
            best_result = res

        if save_video:
            if video_writer is None:
                qh, qw = quad.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(str(output_video_path), fourcc, 25.0, (qw, qh))
            video_writer.write(quad)

    if video_writer is not None:
        video_writer.release()
        print(f" -> Video trực quan hóa đã lưu: {output_video_path}")

    # Lưu preview frame có tín hiệu mạnh nhất
    preview_img_path = output_dir / f"{video_tag}_{Path(video_path).stem}_best_frame_{best_frame_idx}.png"
    if best_quad is not None:
        cv2.imwrite(str(preview_img_path), best_quad)
        print(f" -> Snapshot tiêu biểu đã lưu: {preview_img_path}")

    # Tổng hợp thống kê
    all_max_res = [fm["max_motion_residual"] for fm in frame_metrics]
    all_mean_res = [fm["mean_motion_residual"] for fm in frame_metrics]
    all_snr = [fm["snr"] for fm in frame_metrics]
    all_anomaly_blobs = [fm["detected_blobs_count"] for fm in frame_metrics]

    summary = {
        "video_path": video_path,
        "video_tag": video_tag,
        "total_frames_analyzed": len(frame_metrics),
        "peak_motion_residual": float(np.max(all_max_res)) if all_max_res else 0.0,
        "mean_motion_residual": float(np.mean(all_mean_res)) if all_mean_res else 0.0,
        "mean_snr": float(np.mean(all_snr)) if all_snr else 0.0,
        "max_snr": float(np.max(all_snr)) if all_snr else 0.0,
        "total_anomaly_frames": sum(1 for b in all_anomaly_blobs if b > 0),
        "anomaly_frame_ratio": float(np.mean([1 if b > 0 else 0 for b in all_anomaly_blobs])) if all_anomaly_blobs else 0.0,
        "best_frame_index": best_frame_idx,
        "preview_image": str(preview_img_path),
        "output_video": str(output_video_path) if save_video else None,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Chạy pipeline Optical Flow Motion Anomaly Detection trên Registered Frames"
    )
    parser.add_argument(
        "--normal-video",
        default="data/stationary_swirl/raw/normal/shadow_bubble/IMG_0736.MOV",
        help="Đường dẫn video bình thường để học template F_normal",
    )
    parser.add_argument(
        "--anomaly-video",
        default="data/stationary_swirl/raw/anomaly/single_paper/IMG_0740.MOV",
        help="Đường dẫn video chứa dị vật để kiểm tra",
    )
    parser.add_argument(
        "--normal-crop-json",
        default=None,
        help="Đường dẫn crop_regions.json cho video bình thường (tự động phát hiện nếu bỏ trống)",
    )
    parser.add_argument(
        "--anomaly-crop-json",
        default=None,
        help="Đường dẫn crop_regions.json cho video dị vật (tự động phát hiện nếu bỏ trống)",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/results/kinematics/optical_flow",
        help="Thư mục xuất ảnh và video kết quả",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=90,
        help="Số lượng registered frames tối đa cần phân tích",
    )
    parser.add_argument(
        "--target-width",
        type=int,
        default=360,
        help="Chiều rộng chuẩn hóa không gian",
    )
    parser.add_argument(
        "--target-height",
        type=int,
        default=720,
        help="Chiều cao chuẩn hóa không gian",
    )
    parser.add_argument(
        "--anomaly-threshold",
        type=float,
        default=None,
        help="Ngưỡng phát hiện dị vật trên Motion Residual (mặc định: tự động hiệu chuẩn theo baseline)",
    )
    parser.add_argument(
        "--ignore-top-ratio",
        type=float,
        default=0.08,
        help="Tỉ lệ vùng mặt nước trên cùng bị bỏ qua để tránh nhiễu ngấn nước",
    )
    parser.add_argument(
        "--ignore-border-ratio",
        type=float,
        default=0.05,
        help="Tỉ lệ vùng mép thân chai hai bên bị bỏ qua",
    )
    parser.add_argument(
        "--residual-mode",
        choices=["magnitude", "vector"],
        default="magnitude",
        help="Chế độ tính sai lệch R_t: 'magnitude' (|Ft - Fnormal|) hoặc 'vector' (||Ft - Fnormal||_2)",
    )
    parser.add_argument(
        "--no-video",
        action="store_true",
        help="Không xuất video mp4 kết quả",
    )

    args = parser.parse_args()

    target_size = (args.target_width, args.target_height)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("OPTICAL FLOW MOTION ANOMALY DETECTION PIPELINE")
    print("=" * 70)
    print(f"Normal Video     : {args.normal_video}")
    print(f"Anomaly Video    : {args.anomaly_video}")
    print(f"Target Size      : {target_size}")
    print(f"Threshold        : {'[Auto Calibrate]' if args.anomaly_threshold is None else args.anomaly_threshold}")
    print(f"Residual Mode    : {args.residual_mode}")
    print(f"Ignore Top Ratio : {args.ignore_top_ratio}")
    print(f"Ignore Border    : {args.ignore_border_ratio}")
    print(f"Output Dir       : {output_dir}")

    # Bước 1: Khởi tạo detector
    detector = OpticalFlowAnomalyDetector(
        anomaly_threshold=args.anomaly_threshold,
        residual_mode=args.residual_mode,
        ignore_top_ratio=args.ignore_top_ratio,
        ignore_border_ratio=args.ignore_border_ratio,
    )

    # Bước 2: Nạp video bình thường để học F_normal
    print("\n[Bước 1/4] Nạp video bình thường và học mẫu chuẩn F_normal...")
    normal_frames, normal_meta = read_registered_frames(
        video_path=args.normal_video,
        crop_config_path=args.normal_crop_json,
        max_frames=args.max_frames,
        target_size=target_size,
    )
    detector.fit_normal_flow(normal_frames)
    print(
        f" -> Đã học F_normal thành công (kích thước mẫu: {detector.normal_magnitude.shape}, "
        f"mean magnitude: {np.mean(detector.normal_magnitude):.4f})"
    )
    print(
        f" -> Baseline Normal Stats: mean={detector.normal_stats.get('mean', 0.0):.3f}, "
        f"std={detector.normal_stats.get('std', 0.0):.3f}, "
        f"p95={detector.normal_stats.get('p95', 0.0):.3f}, "
        f"p99={detector.normal_stats.get('p99', 0.0):.3f}"
    )
    print(f" -> Ngưỡng Anomaly Threshold áp dụng: {detector.anomaly_threshold:.3f}")

    # Lưu ảnh mẫu F_normal để đối sánh
    f_normal_vis = colorize_map(detector.normal_magnitude, cv2.COLORMAP_TURBO)
    f_normal_path = output_dir / "F_normal_magnitude_template.png"
    cv2.imwrite(str(f_normal_path), f_normal_vis)
    print(f" -> Mẫu F_normal đã lưu tại: {f_normal_path}")

    # Bước 3: Chạy pipeline trên video bình thường (Normal Baseline Evaluation)
    print("\n[Bước 2/4] Chạy đánh giá trên video bình thường (Baseline)...")
    normal_summary = run_pipeline_on_video(
        detector=detector,
        video_path=args.normal_video,
        crop_config_path=args.normal_crop_json,
        video_tag="normal",
        output_dir=output_dir,
        max_frames=args.max_frames,
        target_size=target_size,
        save_video=not args.no_video,
    )

    # Bước 4: Chạy pipeline trên video dị vật (Anomaly Evaluation)
    print("\n[Bước 3/4] Chạy đánh giá trên video chứa dị vật (Foreign Object)...")
    anomaly_summary = run_pipeline_on_video(
        detector=detector,
        video_path=args.anomaly_video,
        crop_config_path=args.anomaly_crop_json,
        video_tag="anomaly",
        output_dir=output_dir,
        max_frames=args.max_frames,
        target_size=target_size,
        save_video=not args.no_video,
    )

    # Bước 5: Báo cáo kết quả và so sánh
    print("\n[Bước 4/4] Báo cáo đối sánh định lượng:")
    comparison = {
        "pipeline_config": {
            "target_size": target_size,
            "anomaly_threshold": float(detector.anomaly_threshold),
            "residual_mode": args.residual_mode,
            "ignore_top_ratio": args.ignore_top_ratio,
            "ignore_border_ratio": args.ignore_border_ratio,
            "max_frames_analyzed": args.max_frames,
            "baseline_stats": detector.normal_stats,
        },
        "normal_video_evaluation": normal_summary,
        "anomaly_video_evaluation": anomaly_summary,
        "separation_metrics": {
            "peak_residual_ratio (anomaly / normal)": round(
                anomaly_summary["peak_motion_residual"] / max(normal_summary["peak_motion_residual"], 1e-4), 3
            ),
            "mean_snr_difference": round(
                anomaly_summary["mean_snr"] - normal_summary["mean_snr"], 3
            ),
            "anomaly_frame_ratio_anomaly": anomaly_summary["anomaly_frame_ratio"],
            "anomaly_frame_ratio_normal": normal_summary["anomaly_frame_ratio"],
        },
    }

    metrics_file = output_dir / "metrics_comparison.json"
    metrics_file.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 70)
    print(f"KẾT QUẢ ĐỐI SÁNH:")
    print(f"  - Video bình thường: Peak Residual = {normal_summary['peak_motion_residual']:.3f}, Mean Residual = {normal_summary['mean_motion_residual']:.3f}, Tỉ lệ frame dị vật = {normal_summary['anomaly_frame_ratio']*100:.1f}%")
    print(f"  - Video dị vật      : Peak Residual = {anomaly_summary['peak_motion_residual']:.3f}, Mean Residual = {anomaly_summary['mean_motion_residual']:.3f}, Tỉ lệ frame dị vật = {anomaly_summary['anomaly_frame_ratio']*100:.1f}%")
    print(f"  - Tỉ số cách biệt Peak Residual: {comparison['separation_metrics']['peak_residual_ratio (anomaly / normal)']}x")
    print(f"  - File chi tiết lưu tại: {metrics_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
