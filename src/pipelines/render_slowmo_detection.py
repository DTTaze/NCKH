"""
Script render video phân tích động học dị vật ở tốc độ chậm (Slow-Motion Visualizer).

Tính năng:
- Khoanh vùng dị vật (Bounding Box đỏ) kèm dấu vết quỹ đạo (Trajectory Trail).
- Đánh dấu các ứng viên bị lọc: Bọt khí (Cyan: Bubble Filtered), Lóa sáng (Yellow: Glare Filtered).
- HUD trực quan hóa trạng thái: Nhãn (NORMAL / ABNORMAL), Anomaly Score, Vận tốc, Tọa độ.
- Xuất video chuẩn MP4 tốc độ chậm (8 - 10 FPS) để quan sát chi tiết từng vi chuyển động.
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np

from src.data.crop_loader import read_registered_frames
from src.models.kinematic_detector import KinematicOpticalFlowDetector, CandidateBlob, MotionTrack


def render_annotated_slowmo(
    video_path: str,
    output_path: str,
    max_frames: int = 150,
    frame_step: int = 2,
    slowmo_fps: float = 8.0,
    show_bubbles: bool = True,
) -> Dict[str, Any]:
    """
    Render video slow-motion khoanh vùng dị vật và hiển thị phân tích động học.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n[RENDER] Bắt đầu xử lý: {video_path.name}")
    print(f"         Đích xuất: {output_path}")

    # Đọc frames đã registered
    frames, meta = read_registered_frames(
        video_path=video_path,
        max_frames=max_frames,
        start_frame=15,
        frame_step=frame_step,
    )
    total_frames = len(frames)
    if total_frames < 2:
        raise ValueError("Video không đủ frame để phân tích.")

    h, w = frames[0].shape[:2]

    # Khởi tạo mô hình
    detector = KinematicOpticalFlowDetector(
        flow_thresh=0.8,
        diff_thresh=12,
        min_blob_area=15,
        max_blob_area=5000,
        glare_saturation_thresh=245,
        bubble_vy_thresh=-0.5,
        bubble_circularity_thresh=0.65,
        min_track_length=4,
        ignore_top_ratio=0.10,
    )

    # Chạy pre-scan toàn bộ video để có final decision và score
    decision = detector.process_video_frames(frames)
    final_pred = decision["prediction"]
    final_score = decision["score"]
    best_cand = decision["candidate"]

    print(f"         Kết quả: {final_pred} (Score: {final_score:.2f})")

    # Reset detector để chạy lại từng frame và ghi video trực quan
    detector.reset()

    # Khởi tạo VideoWriter (MP4)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_writer = cv2.VideoWriter(str(output_path), fourcc, slowmo_fps, (w, h))

    prev_gray = detector.preprocess_frame(frames[0])

    # Lưu trữ các vết quỹ đạo lịch sử để vẽ trail mượt mà
    active_trails: Dict[int, List[Tuple[int, int]]] = {}

    for i in range(total_frames):
        orig_frame = frames[i].copy()
        annotated = orig_frame.copy()

        current_candidates: List[CandidateBlob] = []
        if i > 0:
            curr_gray = detector.preprocess_frame(frames[i])
            current_candidates, _, _, _ = detector.extract_candidates(curr_gray, prev_gray)
            detector.update_tracks(current_candidates, frame_idx=i)
            prev_gray = curr_gray

        # 1. Vẽ các bóng bọt khí đã bị lọc (màu Cyan / xanh lơ) nếu có
        if show_bubbles:
            for c in current_candidates:
                bx, by, bw, bh = c.bbox
                if c.tag == "BUBBLE":
                    # Vẽ hộp nét đứt / mỏng màu xanh nhạt
                    cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (255, 230, 0), 1)
                    cv2.putText(
                        annotated,
                        "Bubble (Filtered)",
                        (bx, max(12, by - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.32,
                        (255, 230, 0),
                        1,
                        cv2.LINE_AA,
                    )
                elif c.tag == "GLARE":
                    cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (0, 215, 255), 1)
                    cv2.putText(
                        annotated,
                        "Glare",
                        (bx, max(12, by - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.32,
                        (0, 215, 255),
                        1,
                        cv2.LINE_AA,
                    )

        # 2. Cập nhật và vẽ quỹ đạo của các Track dị vật ĐANG HOẠT ĐỘNG tại frame hiện tại
        active_current_tracks = [t for t in detector.active_tracks if len(t.frames) > 0 and t.frames[-1] == i]
        has_active_confirmed = any(t.confirmed for t in active_current_tracks)
        has_active_candidate = len(active_current_tracks) > 0

        for t in active_current_tracks:
            if t.length < 2:
                continue

            # Điểm tâm của các frame gần nhất (tối đa 15 frame gần nhất để vệt trail gọn gàng)
            trail_len = min(15, len(t.centroids))
            pts = [(int(cx), int(cy)) for cx, cy in t.centroids[-trail_len:]]

            # Xác định màu sắc: Đỏ nếu confirmed/dị vật, Cam nếu là ứng viên đang bám vết
            if t.confirmed:
                color = (0, 0, 255)      # Đỏ BGR
                box_thickness = 2
                tag_prefix = "FOREIGN OBJ"
            else:
                color = (0, 140, 255)    # Cam BGR
                box_thickness = 1
                tag_prefix = "CANDIDATE"

            # Vẽ đường quỹ đạo vệt mờ dần (motion trajectory trail)
            for p_idx in range(1, len(pts)):
                alpha = p_idx / len(pts)
                thickness = max(1, int(2 * alpha))
                cv2.line(annotated, pts[p_idx - 1], pts[p_idx], color, thickness)

            # Vẽ Bounding box tại vị trí của frame hiện tại
            bx, by, bw, bh = t.bboxes[-1]
            cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, box_thickness)
            cv2.circle(annotated, pts[-1], 3, (0, 255, 255), -1)

            # Nhãn cho dị vật / ứng viên
            speed_val = t.flow_mags[-1] if t.flow_mags else 0.0
            tag_text = f"{tag_prefix} #{t.track_id} (v={speed_val:.1f})"
            cv2.putText(
                annotated,
                tag_text,
                (bx, max(14, by - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                color,
                1,
                cv2.LINE_AA,
            )

            # Vẽ crosshair nhắm mục tiêu nếu là dị vật đã xác nhận
            if t.confirmed:
                cx_box = bx + bw // 2
                cy_box = by + bh // 2
                cv2.drawMarker(
                    annotated,
                    (cx_box, cy_box),
                    (0, 0, 255),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=12,
                    thickness=1,
                )

        # 3. HUD Thiết kế Đồ họa Cao cấp (Heads-Up Display)
        # Top HUD Banner: Thanh nền đen trong suốt
        hud_overlay = annotated.copy()
        cv2.rectangle(hud_overlay, (0, 0), (w, 65), (15, 15, 20), -1)
        # Bottom HUD Banner
        cv2.rectangle(hud_overlay, (0, h - 35), (w, h), (15, 15, 20), -1)
        cv2.addWeighted(hud_overlay, 0.75, annotated, 0.25, 0, annotated)

        # Hiển thị Badge Trạng thái thời gian thực theo từng khung hình
        if has_active_confirmed:
            badge_color = (0, 0, 230)  # Đỏ
            badge_text = "● ABNORMAL - FOREIGN OBJECT ACTIVE"
        elif has_active_candidate:
            badge_color = (0, 140, 255)  # Cam
            badge_text = "● SUSPICIOUS MOTION DETECTED"
        else:
            badge_color = (0, 200, 50)  # Xanh lục
            badge_text = "● NORMAL - CLEAR (NO MOTION)"

        cv2.putText(
            annotated,
            badge_text,
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            badge_color,
            2,
            cv2.LINE_AA,
        )

        info_line_1 = f"Video: {video_path.name}  |  Overall: {final_pred} (Score: {final_score:.2f})  |  Frame: {i+1}/{total_frames} (Slow-Mo {slowmo_fps} FPS)"
        cv2.putText(
            annotated,
            info_line_1,
            (12, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )

        active_track_count = len(active_current_tracks)
        confirmed_count = len([t for t in active_current_tracks if t.confirmed])
        info_line_2 = f"Active Objects: {active_track_count} (Confirmed: {confirmed_count})  |  Filtered Bubbles: {detector.rejected_bubbles_count}  |  Glares: {detector.rejected_glares_count}"
        cv2.putText(
            annotated,
            info_line_2,
            (12, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )

        # Bottom HUD: Chỉ hiển thị tọa độ khi có đối tượng đang di chuyển
        if active_current_tracks:
            lead_track = max(active_current_tracks, key=lambda t: t.length)
            lbx, lby, lbw, lbh = lead_track.bboxes[-1]
            cand_str = f"Active ROI #{lead_track.track_id}: x={lbx}, y={lby}, w={lbw}, h={lbh} | Area={lead_track.areas[-1]:.0f}px"
        else:
            cand_str = "Status: No suspicious motion in current frame"

        cv2.putText(
            annotated,
            cand_str,
            (12, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        out_writer.write(annotated)

    out_writer.release()
    print(f"[RENDER XONG] Đã lưu video slow-mo thành công: {output_path} ({total_frames} frames @ {slowmo_fps} FPS)")

    return {
        "video_name": video_path.name,
        "output_path": str(output_path),
        "prediction": final_pred,
        "score": final_score,
        "frames_rendered": total_frames,
    }


def main():
    parser = argparse.ArgumentParser(description="Render Slow-Motion Foreign Object Detection Videos")
    parser.add_argument("--normal_video", type=str, default="dataset/val/normal/IMG_0731.MOV")
    parser.add_argument("--abnormal_video", type=str, default="dataset/val/abnormal/IMG_0707.MOV")
    parser.add_argument("--output_dir", type=str, default="experiments/results/videos")
    parser.add_argument("--max_frames", type=int, default=120)
    parser.add_argument("--frame_step", type=int, default=2)
    parser.add_argument("--slowmo_fps", type=float, default=8.0)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=======================================================")
    print("      RENDER SLOW-MOTION DETECTION VIDEOS")
    print("=======================================================")

    # 1. Render Normal Video
    if args.normal_video and Path(args.normal_video).exists():
        normal_out = out_dir / f"slowmo_val_normal_{Path(args.normal_video).stem}.mp4"
        render_annotated_slowmo(
            video_path=args.normal_video,
            output_path=str(normal_out),
            max_frames=args.max_frames,
            frame_step=args.frame_step,
            slowmo_fps=args.slowmo_fps,
        )

    # 2. Render Abnormal Video
    if args.abnormal_video and Path(args.abnormal_video).exists():
        abnormal_out = out_dir / f"slowmo_val_abnormal_{Path(args.abnormal_video).stem}.mp4"
        render_annotated_slowmo(
            video_path=args.abnormal_video,
            output_path=str(abnormal_out),
            max_frames=args.max_frames,
            frame_step=args.frame_step,
            slowmo_fps=args.slowmo_fps,
        )


if __name__ == "__main__":
    main()
