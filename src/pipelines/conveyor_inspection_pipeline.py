"""
Pipeline Thực thi Kiểm định Dị vật Chai Nước trên Băng chuyền Di chuyển Liên tục.
(Conveyor Belt Water Bottle Foreign Object Inspection Pipeline)

Quy trình:
1. Nhận luồng video từ camera băng chuyền (hoặc video tệp, hoặc bộ mô phỏng ConveyorSimulator).
2. Phát hiện và bám vết vị trí các chai nước không nhãn mác (ConveyorBottleTracker).
3. Đưa khung hình về vùng chỉ có chai nước và căn chỉnh chuyển động (Bottle Spatial Registration).
4. Phân tích động học quang lưu (Kinematic Optical Flow & Spatio-Temporal Motion Analysis).
5. Phán quyết phân loại: PASSED (Normal) / DEFECTIVE (Abnormal: Foreign Object).
6. Xuất video giám sát chuẩn công nghiệp có HUD và bảng báo cáo số liệu CSV.
"""

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np
import yaml

from src.data.conveyor_simulator import ConveyorSimulator
from src.models.conveyor_tracker import BottleInspectionStatus, ConveyorBottleTracker, TrackedBottle
from src.models.kinematic_detector import KinematicOpticalFlowDetector


def load_yaml_config(config_path: Union[str, Path]) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_industrial_hud(
    main_frame: np.ndarray,
    active_bottles: List[TrackedBottle],
    tracker: ConveyorBottleTracker,
    frame_idx: int,
    fps: float,
    current_inspecting_bottle: Optional[TrackedBottle] = None,
    last_evaluated_bottle: Optional[TrackedBottle] = None,
    latest_flow_heatmap: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Vẽ giao diện điều khiển giám sát công nghiệp (Industrial Inspection HUD).
    Gồm:
    1. Vùng kiểm định trung tâm (Inspection Zone).
    2. Bounding box chai với mã màu trực quan:
       - Vàng cam: Đang kiểm định (INSPECTING)
       - Xanh lá: Đạt chuẩn (PASSED / NORMAL)
       - Đỏ: Phát hiện dị vật (DEFECTIVE / REJECT)
    3. Bảng phụ bên phải (Inspection Dashboard) hiển thị chi tiết thân chai đã căn chỉnh,
       Heatmap trường quang lưu và tọa độ dị vật.
    """
    h, w = main_frame.shape[:2]
    canvas = main_frame.copy()

    # 1. Vẽ vùng kiểm định (Inspection Zone)
    x1, x2 = tracker.get_inspection_zone_pixels(w)

    # Lớp phủ mờ nhẹ ngoài vùng kiểm định
    zone_overlay = canvas.copy()
    cv2.rectangle(zone_overlay, (x1, 0), (x2, h), (0, 255, 200), -1)
    cv2.addWeighted(zone_overlay, 0.08, canvas, 0.92, 0, canvas)

    # Vạch ranh giới vùng kiểm định
    cv2.line(canvas, (x1, 0), (x1, h), (0, 220, 255), 2)
    cv2.line(canvas, (x2, 0), (x2, h), (0, 220, 255), 2)
    cv2.putText(
        canvas,
        "INSPECTION ZONE",
        (x1 + 10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )

    # 2. Vẽ thông tin từng chai trên băng chuyền
    for b in active_bottles:
        bx, by, bw, bh = b.current_bbox
        if bw == 0 or bh == 0:
            continue

        # Màu sắc theo trạng thái
        if b.status == BottleInspectionStatus.PASSED:
            color = (0, 230, 80)      # Xanh lá
            status_text = "PASS"
        elif b.status == BottleInspectionStatus.DEFECTIVE:
            color = (0, 30, 255)      # Đỏ
            status_text = f"REJECT (Score: {b.anomaly_score:.2f})"
        elif b.status == BottleInspectionStatus.INSPECTING:
            color = (0, 180, 255)     # Vàng cam
            status_text = f"INSPECTING ({len(b.stabilized_frames)}f)"
        else:
            color = (200, 200, 200)   # Xám
            status_text = "APPROACHING"

        # Vẽ bounding box
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), color, 2)

        # Nhãn thông tin trên đầu chai
        header_y = max(25, by - 10)
        label = f"BOTTLE #{b.bottle_id} | {status_text}"
        # Nền đen cho chữ dễ đọc
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (bx, header_y - th - 4), (bx + tw + 6, header_y + 2), (20, 20, 20), -1)
        cv2.putText(
            canvas,
            label,
            (bx + 3, header_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

        # Nếu là chai có dị vật, vẽ cảnh báo bổ sung
        if b.status == BottleInspectionStatus.DEFECTIVE:
            cv2.circle(canvas, (int(bx + bw / 2), int(by + bh / 2)), 18, (0, 0, 255), 2)
            cv2.putText(
                canvas, "!", (int(bx + bw / 2) - 4, int(by + bh / 2) + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2
            )

    # 3. Thanh trạng thái trên cùng (Top Banner)
    banner_h = 45
    banner = canvas.copy()
    cv2.rectangle(banner, (0, 0), (w, banner_h), (25, 25, 30), -1)
    cv2.addWeighted(banner, 0.85, canvas, 0.15, 0, canvas)

    info_left = f"FRAME: {frame_idx:04d} | FPS: {fps:.1f} | BELT SPEED: {abs(tracker.conveyor_speed_estimate):.1f} px/f"
    cv2.putText(canvas, info_left, (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)

    # Thống kê tổng số chai đã kiểm
    total_inspected = len([b for b in tracker.completed_bottles + tracker.active_bottles if b.inspection_done])
    total_defective = len([b for b in tracker.completed_bottles + tracker.active_bottles if b.status == BottleInspectionStatus.DEFECTIVE])
    info_right = f"TOTAL: {total_inspected} | PASSED: {total_inspected - total_defective} | DEFECTIVE: {total_defective}"
    (rw, _), _ = cv2.getTextSize(info_right, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(canvas, info_right, (w - rw - 15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 1, cv2.LINE_AA)

    # 4. Side Panel: Khung hiển thị chi tiết (Inspection Dashboard)
    # Ghép bảng phụ bên phải kích thước 360 x H
    side_w = 340
    panel = np.full((h, side_w, 3), (35, 38, 42), dtype=np.uint8)

    # Tiêu đề Side Panel
    cv2.rectangle(panel, (0, 0), (side_w, 40), (20, 22, 25), -1)
    cv2.putText(panel, "REAL-TIME BOTTLE ROI", (15, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 2, cv2.LINE_AA)

    # Chọn chai để hiển thị: chai đang trong zone hoặc chai vừa đánh giá xong
    display_bottle = current_inspecting_bottle or last_evaluated_bottle

    if display_bottle is not None and len(display_bottle.stabilized_frames) > 0:
        # Lấy frame căn chỉnh mới nhất
        st_frame = display_bottle.stabilized_frames[-1]
        # Resize để vừa với side panel (ví dụ: rộng 150, cao 300)
        disp_w, disp_h = 150, 300
        resized_bottle = cv2.resize(st_frame, (disp_w, disp_h))

        # Hiển thị frame gốc căn chỉnh
        panel_y_start = 55
        panel[panel_y_start : panel_y_start + disp_h, 15 : 15 + disp_w] = resized_bottle
        cv2.rectangle(panel, (15, panel_y_start), (15 + disp_w, panel_y_start + disp_h), (120, 120, 120), 1)
        cv2.putText(panel, "1. Stabilized ROI", (15, panel_y_start + disp_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # Hiển thị Optical Flow Heatmap nếu có
        if latest_flow_heatmap is not None:
            resized_flow = cv2.resize(latest_flow_heatmap, (disp_w, disp_h))
            panel[panel_y_start : panel_y_start + disp_h, 175 : 175 + disp_w] = resized_flow
            cv2.rectangle(panel, (175, panel_y_start), (175 + disp_w, panel_y_start + disp_h), (120, 120, 120), 1)
            cv2.putText(panel, "2. Kinematic Flow", (175, panel_y_start + disp_h + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        # Thông tin chi tiết của chai đang kiểm định
        info_y = panel_y_start + disp_h + 45
        cv2.line(panel, (15, info_y - 10), (side_w - 15, info_y - 10), (60, 65, 70), 1)

        b_id_str = f"Bottle ID      : #{display_bottle.bottle_id}"
        frames_str = f"Inspected Frames: {len(display_bottle.stabilized_frames)}"
        status_str = f"Status         : {display_bottle.status.value}"
        score_str = f"Anomaly Score  : {display_bottle.anomaly_score:.2f}"

        cv2.putText(panel, b_id_str, (15, info_y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)
        cv2.putText(panel, frames_str, (15, info_y + 35), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 220, 220), 1)

        # Đổi màu kết quả
        res_color = (0, 230, 80) if display_bottle.prediction == "NORMAL" else (
            (0, 40, 255) if display_bottle.prediction == "ABNORMAL" else (0, 180, 255)
        )
        cv2.putText(panel, status_str, (15, info_y + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.48, res_color, 1)
        cv2.putText(panel, score_str, (15, info_y + 75), cv2.FONT_HERSHEY_SIMPLEX, 0.48, res_color, 1)

        if display_bottle.detection_details:
            details = display_bottle.detection_details
            b_cnt = details.get("rejected_bubbles_count", 0)
            g_cnt = details.get("rejected_glares_count", 0)
            t_cnt = details.get("confirmed_tracks_count", 0)
            cv2.putText(panel, f"Bubbles Filtered: {b_cnt}", (15, info_y + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
            cv2.putText(panel, f"Glares Filtered : {g_cnt}", (15, info_y + 115), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
            cv2.putText(panel, f"Confirmed Tracks: {t_cnt}", (15, info_y + 135), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
    else:
        cv2.putText(panel, "WAITING FOR BOTTLE...", (45, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 120), 1)

    # Ghép ngang canvas và side panel
    full_view = np.hstack((canvas, panel))
    return full_view


def run_conveyor_inspection_pipeline(
    input_source: Optional[str] = None,
    config_path: str = "configs/conveyor_inspection.yaml",
    output_video_path: Optional[str] = None,
    report_csv_path: Optional[str] = None,
    max_frames: int = 0,
    simulate: bool = False,
    show_window: bool = False,
) -> Dict[str, Any]:
    """
    Thực thi toàn bộ pipeline kiểm định chai nước trên băng chuyền.
    """
    # 1. Nạp cấu hình
    cfg_file = Path(config_path)
    if cfg_file.exists():
        cfg = load_yaml_config(cfg_file)
    else:
        cfg = {}

    conveyor_cfg = cfg.get("conveyor", {})
    detector_cfg = cfg.get("kinematic_detector", {})
    out_cfg = cfg.get("output", {})

    output_video_path = output_video_path or out_cfg.get(
        "output_video_path", "experiments/results/videos/conveyor_inspection_output.mp4"
    )
    report_csv_path = report_csv_path or out_cfg.get(
        "report_csv_path", "experiments/results/metrics/system/conveyor_inspection_report.csv"
    )

    # 2. Khởi tạo ConveyorBottleTracker & KinematicOpticalFlowDetector
    tracker = ConveyorBottleTracker(
        inspection_zone=tuple(conveyor_cfg.get("inspection_zone", [0.25, 0.75])),
        direction=conveyor_cfg.get("direction", "left_to_right"),
        target_bottle_size=tuple(conveyor_cfg.get("target_bottle_size", [360, 720])),
        min_aspect_ratio=conveyor_cfg.get("min_aspect_ratio", 1.6),
        max_aspect_ratio=conveyor_cfg.get("max_aspect_ratio", 5.0),
        min_bottle_area=conveyor_cfg.get("min_bottle_area", 5000),
        max_bottle_area=conveyor_cfg.get("max_bottle_area", 500000),
        max_association_dist=conveyor_cfg.get("max_association_dist", 90.0),
        max_disappeared=conveyor_cfg.get("max_disappeared", 6),
        min_inspection_frames=conveyor_cfg.get("min_inspection_frames", 12),
        max_inspection_frames=conveyor_cfg.get("max_inspection_frames", 60),
    )

    detector = KinematicOpticalFlowDetector(
        pyr_scale=detector_cfg.get("pyr_scale", 0.5),
        levels=detector_cfg.get("levels", 3),
        winsize=detector_cfg.get("winsize", 15),
        iterations=detector_cfg.get("iterations", 3),
        poly_n=detector_cfg.get("poly_n", 5),
        poly_sigma=detector_cfg.get("poly_sigma", 1.2),
        flow_thresh=detector_cfg.get("flow_thresh", 0.6),
        diff_thresh=detector_cfg.get("diff_thresh", 10),
        min_blob_area=detector_cfg.get("min_blob_area", 15),
        max_blob_area=detector_cfg.get("max_blob_area", 5000),
        glare_saturation_thresh=detector_cfg.get("glare_saturation_thresh", 245),
        bubble_vy_thresh=detector_cfg.get("bubble_vy_thresh", -0.4),
        bubble_circularity_thresh=detector_cfg.get("bubble_circularity_thresh", 0.65),
        min_track_length=detector_cfg.get("min_track_length", 4),
        max_association_dist=detector_cfg.get("max_association_dist", 45.0),
    )

    # 3. Nguồn cấp dữ liệu: Mô phỏng hoặc Video file / Webcam
    if simulate or input_source is None:
        print("🏭 Khởi động bộ mô phỏng băng chuyền nhà máy (ConveyorSimulator)...")
        simulator = ConveyorSimulator(
            frame_width=1280,
            frame_height=720,
            fps=30,
            belt_speed_px_per_frame=6.0,
            bottle_spacing_px=420,
        )
        total_frames_to_sim = max_frames if max_frames > 0 else 240
        sim_frames = simulator.generate_conveyor_video(
            num_frames=total_frames_to_sim,
            bottles_sequence=["normal", "anomaly", "normal", "anomaly"],
        )
        cap = None
        stream_fps = 30.0
    else:
        print(f"📹 Đang nạp video băng chuyền từ nguồn: {input_source}")
        cap = cv2.VideoCapture(input_source)
        if not cap.isOpened():
            raise IOError(f"Không thể mở nguồn video: {input_source}")
        stream_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # 4. Khởi tạo Video Writer
    writer = None
    Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)

    evaluated_bottles_log: List[Dict[str, Any]] = []
    last_evaluated_bottle: Optional[TrackedBottle] = None
    latest_flow_heatmap: Optional[np.ndarray] = None

    frame_idx = 0
    t_start = time.time()

    try:
        while True:
            if cap is not None:
                ok, raw_frame = cap.read()
                if not ok:
                    break
            else:
                if frame_idx >= len(sim_frames):
                    break
                raw_frame = sim_frames[frame_idx]

            # 1. Cập nhật Conveyor Bottle Tracker
            active_bottles = tracker.update(raw_frame, frame_idx=frame_idx)

            # Xác định chai đang ở trong vùng kiểm tra (để hiển thị side panel)
            current_inspecting = None
            for b in active_bottles:
                if b.status == BottleInspectionStatus.INSPECTING and len(b.stabilized_frames) > 0:
                    current_inspecting = b
                    break

            # 2. Kiểm tra chai nước sẵn sàng để chạy Kinematic Optical Flow
            ready_bottles = tracker.get_bottles_ready_for_inspection()
            for b in ready_bottles:
                print(f"🔬 Đang phân tích động học quang lưu cho Chai #{b.bottle_id} ({len(b.stabilized_frames)} frames)...")
                # Thực hiện pipeline Kinematic Optical Flow trên chuỗi khung hình đã ổn định
                res = detector.process_video_frames(b.stabilized_frames)

                b.prediction = res["prediction"]
                b.anomaly_score = res["score"]
                cand = res.get("candidate", {})
                b.defect_bbox = (cand.get("x", 0), cand.get("y", 0), cand.get("w", 0), cand.get("h", 0))
                b.detection_details = res
                b.inspection_done = True

                if b.prediction == "ABNORMAL":
                    b.status = BottleInspectionStatus.DEFECTIVE
                    print(f"❌ [CẢNH BÁO] Chai #{b.bottle_id}: PHÁT HIỆN DỊ VẬT! (Score: {b.anomaly_score:.2f})")
                else:
                    b.status = BottleInspectionStatus.PASSED
                    print(f"✅ [TIÊU CHUẨN] Chai #{b.bottle_id}: ĐẠT CHUẨN (NORMAL, Score: {b.anomaly_score:.2f})")

                last_evaluated_bottle = b

                # Tạo heatmap minh họa cho chai vừa đánh giá
                if len(b.stabilized_frames) >= 2:
                    g1 = detector.preprocess_frame(b.stabilized_frames[-2])
                    g2 = detector.preprocess_frame(b.stabilized_frames[-1])
                    flow = cv2.calcOpticalFlowFarneback(g1, g2, None, **detector.flow_params)
                    mag = cv2.magnitude(flow[..., 0], flow[..., 1])
                    norm_mag = np.clip(mag / 4.0 * 255.0, 0, 255).astype(np.uint8)
                    latest_flow_heatmap = cv2.applyColorMap(norm_mag, cv2.COLORMAP_TURBO)

                # Lưu nhật ký
                evaluated_bottles_log.append({
                    "bottle_id": b.bottle_id,
                    "first_frame": b.first_frame_idx,
                    "last_frame": b.last_frame_idx,
                    "inspection_frames_count": len(b.stabilized_frames),
                    "prediction": b.prediction,
                    "anomaly_score": b.anomaly_score,
                    "defect_bbox_x": b.defect_bbox[0],
                    "defect_bbox_y": b.defect_bbox[1],
                    "defect_bbox_w": b.defect_bbox[2],
                    "defect_bbox_h": b.defect_bbox[3],
                    "confirmed_tracks": res.get("confirmed_tracks_count", 0),
                    "rejected_bubbles": res.get("rejected_bubbles_count", 0),
                    "rejected_glares": res.get("rejected_glares_count", 0),
                })

            # 3. Vẽ HUD công nghiệp
            hud_frame = create_industrial_hud(
                main_frame=raw_frame,
                active_bottles=active_bottles,
                tracker=tracker,
                frame_idx=frame_idx,
                fps=stream_fps,
                current_inspecting_bottle=current_inspecting,
                last_evaluated_bottle=last_evaluated_bottle,
                latest_flow_heatmap=latest_flow_heatmap,
            )

            # Ghi video đầu ra
            if writer is None:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                h_out, w_out = hud_frame.shape[:2]
                writer = cv2.VideoWriter(str(output_video_path), fourcc, stream_fps, (w_out, h_out))

            writer.write(hud_frame)

            if show_window:
                cv2.imshow("Conveyor Bottle Foreign Object Inspection", hud_frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

            frame_idx += 1
            if max_frames > 0 and frame_idx >= max_frames:
                break

    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if show_window:
            cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    print(f"\n✨ Đã hoàn thành xử lý {frame_idx} frames trong {elapsed:.2f}s ({frame_idx / max(elapsed, 1e-3):.1f} FPS)")

    # 5. Xuất báo cáo CSV
    Path(report_csv_path).parent.mkdir(parents=True, exist_ok=True)
    if evaluated_bottles_log:
        keys = evaluated_bottles_log[0].keys()
        with open(report_csv_path, "w", newline="", encoding="utf-8") as f:
            dict_writer = csv.DictWriter(f, fieldnames=keys)
            dict_writer.writeheader()
            dict_writer.writerows(evaluated_bottles_log)
        print(f"📊 Báo cáo kiểm định đã lưu tại: {report_csv_path}")

    print(f"🎥 Video kết quả có HUD đã lưu tại: {output_video_path}")

    return {
        "total_frames_processed": frame_idx,
        "evaluated_bottles_count": len(evaluated_bottles_log),
        "evaluated_bottles": evaluated_bottles_log,
        "output_video": str(output_video_path),
        "report_csv": str(report_csv_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Conveyor Bottle Foreign Object Inspection Pipeline")
    parser.add_argument("--input", type=str, default=None, help="Đường dẫn file video hoặc index camera")
    parser.add_argument("--config", type=str, default="configs/conveyor_inspection.yaml", help="File cấu hình YAML")
    parser.add_argument("--output", type=str, default=None, help="Đường dẫn file video kết quả xuất ra")
    parser.add_argument("--report", type=str, default=None, help="Đường dẫn file CSV báo cáo kiểm định")
    parser.add_argument("--max_frames", type=int, default=0, help="Số frame tối đa cần xử lý")
    parser.add_argument("--simulate", action="store_true", help="Kích hoạt mô phỏng băng chuyền nhà máy")
    parser.add_argument("--show", action="store_true", help="Hiển thị cửa sổ xem trực tiếp")

    args = parser.parse_args()

    run_conveyor_inspection_pipeline(
        input_source=args.input,
        config_path=args.config,
        output_video_path=args.output,
        report_csv_path=args.report,
        max_frames=args.max_frames,
        simulate=args.simulate,
        show_window=args.show,
    )


if __name__ == "__main__":
    main()
