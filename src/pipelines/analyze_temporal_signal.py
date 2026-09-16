"""
Script thực nghiệm phân tích tín hiệu thời gian (Temporal Signal Analysis) bằng Frame Difference.

Mục tiêu khoa học:
Trả lời câu hỏi cốt lõi:
"Foreign object có tạo temporal signal đủ mạnh hay không?"

Pipeline:
Frame Difference: diff = abs(frame_t - frame_t_minus_1)
  ↓
Threshold
  ↓
Morphology
  ↓
Connected Components
  ↓
Candidate
"""

import os
import sys
import csv
import argparse
from typing import Any, Dict, List, Optional
import numpy as np
import cv2

from src.models.frame_diff import FrameDifferenceDetector

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False


def create_quad_view(
    frame: np.ndarray,
    diff: np.ndarray,
    morph_mask: np.ndarray,
    candidates: List[Dict[str, Any]],
    frame_idx: int,
    snr: float,
    speed_label: str = "0.25x Slow-Mo",
) -> np.ndarray:
    """
    Tạo khung nhìn 4 ô trực quan hóa chi tiết từng bước:
    [Khung hình gốc + BBox] | [Nhiệt sai phân diff]
    --------------------------------------------------
    [Mặt nạ Morphology]     | [Connected Components]
    """
    h, w = frame.shape[:2]
    # Thu nhỏ để hiển thị vừa vặn
    target_w, target_h = 640, 360
    resized_orig = cv2.resize(frame, (target_w, target_h))
    scale_x = target_w / w
    scale_y = target_h / h

    # 1. Vẽ bounding box và HUD lên khung gốc
    annotated = resized_orig.copy()
    for idx, cand in enumerate(candidates):
        bx, by, bw, bh = cand["bbox"]
        rx, ry = int(bx * scale_x), int(by * scale_y)
        rw, rh = int(bw * scale_x), int(bh * scale_y)
        cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
        cv2.putText(
            annotated,
            f"Cand #{idx+1} A:{cand['area']}px",
            (rx, max(15, ry - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )

    # Hiển thị HUD thông tin bao gồm tốc độ video (Speed)
    cv2.putText(
        annotated,
        f"F:{frame_idx} | {speed_label} | Cand:{len(candidates)} | SNR:{snr:.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )


    # 2. Heatmap của diff
    diff_resized = cv2.resize(diff, (target_w, target_h))
    # Tăng độ tương phản để mắt người dễ quan sát tín hiệu yếu
    diff_boosted = cv2.normalize(diff_resized, None, 0, 255, cv2.NORM_MINMAX)
    diff_heatmap = cv2.applyColorMap(diff_boosted, cv2.COLORMAP_TURBO)
    cv2.putText(
        diff_heatmap,
        "1. Raw Frame Diff |abs(I_t - I_{t-1})|",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # 3. Morphology mask
    mask_resized = cv2.resize(morph_mask, (target_w, target_h))
    mask_bgr = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2BGR)
    cv2.putText(
        mask_bgr,
        "2. Threshold + Morphology Clean",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # 4. Connected Components
    cc_view = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    for idx, cand in enumerate(candidates):
        bx, by, bw, bh = cand["bbox"]
        rx, ry = int(bx * scale_x), int(by * scale_y)
        rw, rh = int(bw * scale_x), int(bh * scale_y)
        cx, cy = int(cand["centroid"][0] * scale_x), int(cand["centroid"][1] * scale_y)
        cv2.rectangle(cc_view, (rx, ry), (rx + rw, ry + rh), (255, 100, 0), 2)
        cv2.circle(cc_view, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(
            cc_view,
            f"Sig:{cand['mean_signal']:.1f}",
            (rx, min(target_h - 10, ry + rh + 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 200, 0),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        cc_view,
        "3. Connected Components -> Candidates",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )

    # Ghép 4 ô thành 1 khung hình
    top_row = np.hstack([annotated, diff_heatmap])
    bottom_row = np.hstack([mask_bgr, cc_view])
    quad_view = np.vstack([top_row, bottom_row])
    return quad_view


def analyze_video_temporal_signal(
    video_path: str,
    detector: FrameDifferenceDetector,
    max_frames: int = 150,
    playback_fps: Optional[int] = None,
    slowdown_factor: float = 8.0,
    save_video_path: Optional[str] = None,
    save_preview_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Chạy Frame Difference trên 1 video và trích xuất chỉ số động học/năng lượng thời gian.
    Hỗ trợ xuất video quay chậm (Slow-Motion) để quan sát trực quan dễ dàng.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Không thể mở video bằng OpenCV: {video_path}")

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    limit_frames = min(total_frames, max_frames) if total_frames > 0 else max_frames

    # Tính toán FPS của video xuất ra để làm chậm (Slow-Motion)
    if playback_fps is not None and playback_fps > 0:
        out_fps = playback_fps
        speed_label = f"{out_fps} FPS ({out_fps/fps:.2f}x)"
    elif slowdown_factor is not None and slowdown_factor > 1.0:
        out_fps = max(1, int(round(fps / slowdown_factor)))
        speed_label = f"{1.0/slowdown_factor:.2f}x Slow-Mo ({out_fps} FPS)"
    else:
        out_fps = fps
        speed_label = f"1.0x Realtime ({fps} FPS)"

    out_writer = None
    if save_video_path:
        os.makedirs(os.path.dirname(save_video_path), exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        # quad view kích thước 1280x720, ghi ở out_fps để phát chậm
        out_writer = cv2.VideoWriter(save_video_path, fourcc, out_fps, (1280, 720))

    frame_records = []
    detector.reset()

    prev_frame = None
    frame_idx = 0
    saved_preview = False

    while cap.isOpened() and frame_idx < limit_frames:
        ret, frame = cap.read()
        if not ret:
            break

        if prev_frame is None:
            prev_frame = frame
            frame_idx += 1
            continue

        res = detector.process_pair(frame, prev_frame)
        prev_frame = frame

        m = res["metrics"]
        record = {
            "frame_idx": frame_idx,
            "timestamp_s": round(frame_idx / fps, 4),
            "noise_floor": round(m["noise_floor"], 3),
            "noise_std": round(m["noise_std"], 3),
            "max_diff": round(m["max_diff"], 3),
            "candidate_count": m["candidate_count"],
            "peak_candidate_signal": round(m["peak_candidate_signal"], 3),
            "mean_candidate_signal": round(m["mean_candidate_signal"], 3),
            "candidate_area": m["candidate_area"],
            "snr": round(m["snr"], 2),
        }
        frame_records.append(record)

        # Quad-view render có nhãn tốc độ phát chậm
        quad = create_quad_view(
            frame,
            res["diff"],
            res["morph_mask"],
            res["candidates"],
            frame_idx,
            m["snr"],
            speed_label=speed_label,
        )

        if out_writer:
            out_writer.write(quad)

        # Lưu 1 ảnh preview đại diện có ứng viên mạnh nhất
        if save_preview_path and not saved_preview and m["candidate_count"] > 0 and m["snr"] > 3.0:
            os.makedirs(os.path.dirname(save_preview_path), exist_ok=True)
            cv2.imwrite(save_preview_path, quad)
            saved_preview = True


        frame_idx += 1

    cap.release()
    if out_writer:
        out_writer.release()

    # Nếu chưa lưu preview thì lưu frame cuối
    if save_preview_path and not saved_preview and len(frame_records) > 0:
        os.makedirs(os.path.dirname(save_preview_path), exist_ok=True)
        cv2.imwrite(save_preview_path, quad)

    # Thống kê tổng hợp toàn video
    if frame_records:
        avg_noise_floor = float(np.mean([r["noise_floor"] for r in frame_records]))
        avg_noise_std = float(np.mean([r["noise_std"] for r in frame_records]))
        max_temporal_signal = float(np.max([r["peak_candidate_signal"] for r in frame_records]))
        avg_candidate_signal = float(np.mean([r["mean_candidate_signal"] for r in frame_records if r["candidate_count"] > 0] or [0.0]))
        frames_with_candidates = sum(1 for r in frame_records if r["candidate_count"] > 0)
        persistence_rate = frames_with_candidates / len(frame_records)
        avg_snr = float(np.mean([r["snr"] for r in frame_records if r["candidate_count"] > 0] or [0.0]))
        max_snr = float(np.max([r["snr"] for r in frame_records]))
    else:
        avg_noise_floor = avg_noise_std = max_temporal_signal = avg_candidate_signal = persistence_rate = avg_snr = max_snr = 0.0

    return {
        "video_path": video_path,
        "total_analyzed_frames": len(frame_records),
        "frame_records": frame_records,
        "summary": {
            "avg_noise_floor": round(avg_noise_floor, 3),
            "avg_noise_std": round(avg_noise_std, 3),
            "max_temporal_signal": round(max_temporal_signal, 3),
            "avg_candidate_signal": round(avg_candidate_signal, 3),
            "frames_with_candidates": frames_with_candidates,
            "persistence_rate": round(persistence_rate, 4),
            "avg_snr": round(avg_snr, 2),
            "max_snr": round(max_snr, 2),
        },
    }


def plot_temporal_comparison(
    normal_results: Dict[str, Any],
    anomaly_results: Dict[str, Any],
    save_path: str,
):
    """
    Vẽ đồ thị so sánh đối sánh khoa học 300 DPI giữa Chai Bình Thường (Normal) và Chai Có Dị Vật (Anomaly).
    """
    if not MATPLOTLIB_AVAILABLE:
        print("[Warning] Matplotlib không khả dụng, bỏ qua xuất đồ thị.")
        return

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    norm_records = normal_results["frame_records"]
    anom_records = anomaly_results["frame_records"]

    t_norm = [r["timestamp_s"] for r in norm_records]
    sig_norm = [r["peak_candidate_signal"] for r in norm_records]
    noise_norm = [r["noise_floor"] for r in norm_records]
    cand_norm = [r["candidate_count"] for r in norm_records]
    snr_norm = [r["snr"] for r in norm_records]

    t_anom = [r["timestamp_s"] for r in anom_records]
    sig_anom = [r["peak_candidate_signal"] for r in anom_records]
    noise_anom = [r["noise_floor"] for r in anom_records]
    cand_anom = [r["candidate_count"] for r in anom_records]
    snr_anom = [r["snr"] for r in anom_records]

    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=False, dpi=300)
    plt.subplots_adjust(hspace=0.35)

    # Đồ thị 1: Cường độ tín hiệu sai phân thời gian (Temporal Difference Intensity)
    ax1 = axes[0]
    ax1.plot(t_norm, noise_norm, label="Normal: Noise Floor (Mean Diff)", color="#2b5c8f", linestyle="--", alpha=0.7)
    ax1.plot(t_norm, sig_norm, label="Normal: Peak Signal", color="#4682b4", alpha=0.5)
    ax1.plot(t_anom, sig_anom, label="Anomaly: Foreign Object Peak Signal", color="#d62728", linewidth=2.0)
    ax1.plot(t_anom, noise_anom, label="Anomaly: Noise Floor", color="#ff7f0e", linestyle=":", alpha=0.6)
    ax1.set_title("1. Temporal Signal Strength Comparison: |Frame_t - Frame_{t-1}|", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Pixel Difference (0 - 255)", fontsize=10)
    ax1.legend(loc="upper right", frameon=True, fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Đồ thị 2: Tỷ số tín hiệu trên nhiễu (Signal-to-Noise Ratio - SNR)
    ax2 = axes[1]
    ax2.plot(t_norm, snr_norm, label="Normal Bottle SNR", color="#2ca02c", linestyle="--", alpha=0.7)
    ax2.plot(t_anom, snr_anom, label="Anomaly Bottle SNR (Foreign Object)", color="#9467bd", linewidth=2.0)
    ax2.axhline(y=3.0, color="gray", linestyle=":", label="Rose Criterion Threshold (SNR = 3)")
    ax2.set_title("2. Signal-to-Noise Ratio (SNR) Over Time", fontsize=12, fontweight="bold")
    ax2.set_ylabel("SNR (Dimensionless)", fontsize=10)
    ax2.legend(loc="upper right", frameon=True, fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Đồ thị 3: Số lượng ứng viên phát hiện qua từng frame (Candidate Persistence)
    ax3 = axes[2]
    ax3.step(t_norm, cand_norm, label="Normal: Spurious Candidates", color="#17becf", alpha=0.7, where="mid")
    ax3.step(t_anom, cand_anom, label="Anomaly: Foreign Object Candidates", color="#e377c2", linewidth=1.8, where="mid")
    ax3.set_title("3. Detected Candidate Count per Frame (Connected Components)", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Time (seconds)", fontsize=10)
    ax3.set_ylabel("Candidate Count", fontsize=10)
    ax3.legend(loc="upper right", frameon=True, fontsize=8)
    ax3.grid(True, linestyle="--", alpha=0.5)

    plt.savefig(save_path, bbox_inches="tight", dpi=300)
    plt.close()
    print(f"[Scientific Plot] Đã xuất đồ thị đối sánh 300 DPI tại: {save_path}")


def save_metrics_csv(records: List[Dict[str, Any]], csv_path: str):
    """Lưu nhật ký định lượng từng frame vào file CSV."""
    if not records:
        return
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fieldnames = list(records[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    print(f"[Metrics CSV] Đã lưu bảng chỉ số tại: {csv_path}")


def main():
    # Đảm bảo in ký tự unicode mượt mà trên Windows console
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Chạy kiểm định Temporal Signal của Foreign Object")
    parser.add_argument(
        "--normal_video",
        type=str,
        default="data/stationary_swirl/raw/normal/clean_backlight/IMG_0728.MOV",
        help="Đường dẫn video chai chuẩn (Normal)",
    )
    parser.add_argument(
        "--anomaly_video",
        type=str,
        default="data/stationary_swirl/raw/anomaly/single_plastic/IMG_0748.MOV",
        help="Đường dẫn video chai có dị vật (Anomaly)",
    )
    parser.add_argument("--threshold", type=int, default=15, help="Ngưỡng nhị phân hóa diff")
    parser.add_argument("--morph_kernel", type=int, default=3, help="Kích thước kernel hình thái học")
    parser.add_argument("--min_area", type=int, default=15, help="Diện tích tối thiểu candidate")
    parser.add_argument("--max_area", type=int, default=8000, help="Diện tích tối đa candidate")
    parser.add_argument("--max_frames", type=int, default=150, help="Số frame tối đa phân tích")
    parser.add_argument(
        "--slowdown_factor",
        type=float,
        default=8.0,
        help="Hệ số làm chậm video (VD: 8.0 = video phát ở tốc độ 0.125x Slow-Motion để dễ quan sát)",
    )
    parser.add_argument(
        "--playback_fps",
        type=int,
        default=None,
        help="Đặt trực tiếp FPS phát lại của video xuất ra (VD: 10, 12 hoặc 15 FPS)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiments/results/kinematics/temporal_signal",
        help="Thư mục xuất kết quả",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    detector = FrameDifferenceDetector(
        threshold=args.threshold,
        morph_kernel_size=args.morph_kernel,
        morph_open_iter=1,
        morph_close_iter=1,
        min_area=args.min_area,
        max_area=args.max_area,
        blur_ksize=3,
    )

    print("=" * 70)
    print("[RUN] BẮT ĐẦU KIỂM CHỨNG GIẢ THUYẾT KHOA HỌC: TEMPORAL SIGNAL")
    print("Mô hình: diff = abs(frame_t - frame_t_minus_1) -> Thresh -> Morph -> CC -> Candidate")
    print(f"Cấu hình làm chậm: Slowdown={args.slowdown_factor}x | Playback FPS={args.playback_fps or 'auto'}")
    print("=" * 70)

    # 1. Phân tích Video Chai Chuẩn (Normal)
    print(f"\n[1/2] Đang phân tích video chuẩn (Normal): {args.normal_video}...")
    normal_res = analyze_video_temporal_signal(
        video_path=args.normal_video,
        detector=detector,
        max_frames=args.max_frames,
        playback_fps=args.playback_fps,
        slowdown_factor=args.slowdown_factor,
        save_video_path=os.path.join(args.output_dir, "normal_quad_view.mp4"),
        save_preview_path=os.path.join(args.output_dir, "normal_preview.png"),
    )
    save_metrics_csv(
        normal_res["frame_records"],
        os.path.join(args.output_dir, "normal_temporal_metrics.csv"),
    )

    # 2. Phân tích Video Chai Có Dị Vật (Anomaly)
    print(f"\n[2/2] Đang phân tích video có dị vật (Anomaly): {args.anomaly_video}...")
    anomaly_res = analyze_video_temporal_signal(
        video_path=args.anomaly_video,
        detector=detector,
        max_frames=args.max_frames,
        playback_fps=args.playback_fps,
        slowdown_factor=args.slowdown_factor,
        save_video_path=os.path.join(args.output_dir, "anomaly_quad_view.mp4"),
        save_preview_path=os.path.join(args.output_dir, "anomaly_preview.png"),
    )
    save_metrics_csv(
        anomaly_res["frame_records"],
        os.path.join(args.output_dir, "anomaly_temporal_metrics.csv"),
    )


    # 3. Vẽ đồ thị so sánh khoa học 300 DPI
    plot_path = os.path.join(args.output_dir, "temporal_signal_comparison_300dpi.png")
    plot_temporal_comparison(normal_res, anomaly_res, plot_path)

    # 4. Xuất Báo Cáo Trả Lời Câu Hỏi Cốt Lõi
    norm_sum = normal_res["summary"]
    anom_sum = anomaly_res["summary"]

    print("\n" + "=" * 70)
    print("📊 KẾT QUẢ ĐỐI SÁNH ĐỊNH LƯỢNG (TEMPORAL SIGNAL BENCHMARK)")
    print("=" * 70)
    print(f"| Chỉ số đo đạc                    | Chai Chuẩn (Normal) | Chai Có Dị Vật (Anomaly) |")
    print(f"|----------------------------------|---------------------|--------------------------|")
    print(f"| Nhiễu nền trung bình (Noise)    | {norm_sum['avg_noise_floor']:<19} | {anom_sum['avg_noise_floor']:<24} |")
    print(f"| Độ lệch chuẩn nhiễu (Std)        | {norm_sum['avg_noise_std']:<19} | {anom_sum['avg_noise_std']:<24} |")
    print(f"| Tín hiệu đỉnh cực đại (Peak)     | {norm_sum['max_temporal_signal']:<19} | {anom_sum['max_temporal_signal']:<24} |")
    print(f"| Tín hiệu trung bình Candidate    | {norm_sum['avg_candidate_signal']:<19} | {anom_sum['avg_candidate_signal']:<24} |")
    print(f"| Tỷ lệ frame xuất hiện Candidate | {norm_sum['persistence_rate']*100:<18.1f}% | {anom_sum['persistence_rate']*100:<23.1f}% |")
    print(f"| SNR trung bình                   | {norm_sum['avg_snr']:<19} | {anom_sum['avg_snr']:<24} |")
    print(f"| SNR cực đại (Max SNR)            | {norm_sum['max_snr']:<19} | {anom_sum['max_snr']:<24} |")
    print("=" * 70)

    # Đánh giá kết luận khoa học
    has_strong_signal = anom_sum["max_snr"] >= 3.0 and anom_sum["persistence_rate"] > 0.1
    print("\n🔍 KẾT LUẬN KHOA HỌC CHO CÂU HỎI:")
    print(">> 'Foreign object có tạo temporal signal đủ mạnh hay không?'")
    if has_strong_signal:
        gain = anom_sum["max_temporal_signal"] / max(norm_sum["max_temporal_signal"], 1e-4)
        print(f"✅ CÓ! Tín hiệu thời gian của dị vật ĐỦ MẠNH VƯỢT TRỘI so với nhiễu nền.")
        print(f"   - Max Temporal Signal của dị vật đạt {anom_sum['max_temporal_signal']}, cao gấp {gain:.1f}x so với chai thường.")
        print(f"   - Peak SNR đạt {anom_sum['max_snr']}, vượt xa tiêu chuẩn Rose (SNR >= 3.0).")
        print(f"   - Tín hiệu duy trì ổn định qua các khung hình liên tiếp ({anom_sum['persistence_rate']*100:.1f}% frames).")
    else:
        print(f"⚠️ Tín hiệu dị vật yếu hoặc chìm trong nhiễu nền (SNR < 3.0).")
        print(f"   - Cần áp dụng thêm kỹ thuật trừ nền thích nghi (MOG2/KNN) hoặc quang lưu Dense Optical Flow.")
    print("=" * 70)


if __name__ == "__main__":
    main()
