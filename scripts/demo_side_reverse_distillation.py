"""
Demo độc lập luồng quay ngang thân chai bằng Reverse Distillation.

Mặc định (--mode raw): giữ nguyên video gốc, vẽ khung ROI động, phủ Heatmap
và khoanh bounding box dị vật trực tiếp lên chai đang di chuyển.

Chạy thử:
    python scripts/demo_side_reverse_distillation.py --video "kien/data/thành chai/IMG_0989.MOV"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
FRAME_ANOMALY_DIR = ROOT / "benchmarks" / "frame_anomaly"
if str(FRAME_ANOMALY_DIR) not in sys.path:
    sys.path.insert(0, str(FRAME_ANOMALY_DIR))

from src.models.reverse_distillation.adapter import MaskAwareReverseDistillation  # noqa: E402
from src.phase1.adapter import PreprocessConfig, PreprocessingPipeline  # noqa: E402

DEFAULT_RUN_DIR = (
    ROOT
    / "kien"
    / "output"
    / "model_benchmark"
    / "pilot_phase2_roi14_v2"
    / "reverse_distillation"
    / "reverse_distillation_run_01"
)


def warp_points(pts_xy: np.ndarray, mat_2x3: np.ndarray) -> np.ndarray:
    ones = np.ones((pts_xy.shape[0], 1), dtype=np.float32)
    hom = np.hstack([pts_xy.astype(np.float32), ones])
    return (hom @ mat_2x3.T).astype(np.int32)


def run_demo(
    video_path: Path,
    run_dir: Path,
    output_path: Path,
    mode: str = "raw",
    out_width: int = 1280,
) -> None:
    ckpt_path = run_dir / "checkpoint" / "reverse_distillation_weights.pt"
    calib_path = run_dir / "calibration.json"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy checkpoint: {ckpt_path}")
    if not calib_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy calibration.json: {calib_path}")

    calib = json.loads(calib_path.read_text(encoding="utf-8"))
    frame_thresh = float(calib["frame_threshold"])
    bottle_thresh = float(calib.get("bottle_threshold", frame_thresh))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/4] Loading Reverse Distillation ({device}) từ {ckpt_path.name}...")
    model = MaskAwareReverseDistillation(device=device)
    model.load(ckpt_path)

    print(f"[2/4] Mở video: {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Không thể mở video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    cfg = PreprocessConfig(bottom_exclusion_ratio=0.14)
    pipeline = PreprocessingPipeline(video_path=video_path, cfg=cfg)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    roi_h, roi_w = 512, 256

    if mode == "raw":
        scale = min(1.0, out_width / max(orig_w, 1))
        disp_w = int(round(orig_w * scale))
        disp_h = int(round(orig_h * scale))
    else:
        disp_w, disp_h = roi_w * 2 + 24, roi_h + 70

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, min(fps, 30.0), (disp_w, disp_h))

    print(f"[3/4] Đang xử lý {total_frames} frames (mode={mode}, ngưỡng={frame_thresh:.4f})...")
    t0 = time.perf_counter()
    inspectable_count = 0
    abnormal_count = 0
    scores = []

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        prep = pipeline.process(frame, frame_idx=frame_idx, fps=fps)
        has_roi = prep["canonical_bottle"] is not None and prep["liquid_valid_mask"] is not None

        score = 0.0
        is_abn = False
        amap = None
        imask = None

        if has_roi:
            roi_bgr = prep["canonical_bottle"]
            valid_mask = prep["liquid_valid_mask"]
            pred = model.predict(roi_bgr, valid_mask)
            amap = pred["anomaly_map"]
            imask = pred["inspectable_mask"]

            valid_vals = amap[imask > 0]
            score = float(np.max(valid_vals)) if valid_vals.size > 0 else 0.0
            scores.append(score)
            inspectable_count += 1
            is_abn = score >= frame_thresh
            if is_abn:
                abnormal_count += 1

        if mode == "raw":
            vis = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_AREA)

            if has_roi and amap is not None and imask is not None and "rotation_matrix" in prep:
                inv_m = cv2.invertAffineTransform(prep["rotation_matrix"]).astype(np.float32)
                inv_m[0] *= disp_w / orig_w
                inv_m[1] *= disp_h / orig_h

                # 1. Phủ Heatmap từ không gian canonical lên đúng vị trí chất lỏng trên video raw
                norm_map = np.clip(amap / max(frame_thresh * 1.5, 1e-6), 0.0, 1.0)
                heat_color = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
                warped_heat = cv2.warpAffine(heat_color, inv_m, (disp_w, disp_h), flags=cv2.INTER_LINEAR)
                warped_mask = cv2.warpAffine(imask, inv_m, (disp_w, disp_h), flags=cv2.INTER_NEAREST)

                mask_bool = warped_mask > 0
                if np.any(mask_bool):
                    blended = cv2.addWeighted(vis, 0.55, warped_heat, 0.45, 0)
                    vis[mask_bool] = blended[mask_bool]

                # 2. Vẽ khung ROI động (hộp bao canonical 256x512 + viền vùng lõi inspectable)
                roi_corners = np.array([[0, 0], [roi_w, 0], [roi_w, roi_h], [0, roi_h]], dtype=np.float32)
                warped_corners = warp_points(roi_corners, inv_m)
                cv2.polylines(vis, [warped_corners], isClosed=True, color=(255, 200, 0), thickness=2)

                imask_cnts, _ = cv2.findContours(warped_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(vis, imask_cnts, -1, (0, 230, 230), 2)

                # 3. Khoanh vùng vật thể bất thường trực tiếp trên video raw
                abn_bin = ((amap >= frame_thresh) & (imask > 0)).astype(np.uint8) * 255
                warped_abn = cv2.warpAffine(abn_bin, inv_m, (disp_w, disp_h), flags=cv2.INTER_NEAREST)
                abn_cnts, _ = cv2.findContours(warped_abn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in abn_cnts:
                    if cv2.contourArea(cnt) >= 25:
                        x, y, w, h = cv2.boundingRect(cnt)
                        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 3)
                        cv2.putText(
                            vis,
                            f"Anomaly {score:.2f}",
                            (x, max(24, y - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )

            # HUD thông tin góc trên trái
            cv2.rectangle(vis, (12, 12), (650, 74), (15, 23, 42), -1)
            if has_roi:
                st_txt = "ABNORMAL" if is_abn else "NORMAL"
                st_col = (70, 70, 255) if is_abn else (80, 230, 120)
                hud1 = f"Frame {frame_idx}/{total_frames} | Bottle #{prep['bottle_id']} | Score: {score:.3f} (Thresh: {frame_thresh:.3f})"
            else:
                st_txt = "NO ROI"
                st_col = (180, 180, 180)
                hud1 = f"Frame {frame_idx}/{total_frames} | Tracking..."
            cv2.putText(vis, hud1, (22, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 255), 1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"Reverse Distillation: {st_txt}",
                (22, 63),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                st_col,
                2,
                cv2.LINE_AA,
            )
            writer.write(vis)
        elif has_roi:
            canvas = np.full((disp_h, disp_w, 3), 24, dtype=np.uint8)
            left_panel = prep["canonical_bottle"].copy()
            contours_roi, _ = cv2.findContours(imask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(left_panel, contours_roi, -1, (0, 220, 220), 1)

            norm_map = np.clip(amap / max(frame_thresh * 1.5, 1e-6), 0.0, 1.0)
            heat_color = cv2.applyColorMap((norm_map * 255).astype(np.uint8), cv2.COLORMAP_JET)
            blended = cv2.addWeighted(prep["canonical_bottle"], 0.52, heat_color, 0.48, 0)
            right_panel = np.where((imask > 0)[..., None], blended, prep["canonical_bottle"])

            abn_bin = ((amap >= frame_thresh) & (imask > 0)).astype(np.uint8) * 255
            abn_contours, _ = cv2.findContours(abn_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in abn_contours:
                if cv2.contourArea(cnt) >= 12:
                    x, y, w, h = cv2.boundingRect(cnt)
                    cv2.rectangle(right_panel, (x, y), (x + w, y + h), (0, 0, 255), 2)

            canvas[55 : 55 + roi_h, 8 : 8 + roi_w] = left_panel
            canvas[55 : 55 + roi_h, 16 + roi_w : 16 + roi_w * 2] = right_panel
            writer.write(canvas)

        frame_idx += 1

    cap.release()
    writer.release()
    elapsed = time.perf_counter() - t0

    max_score = max(scores) if scores else 0.0
    # Kết luận cấp video theo đúng bottle_threshold (max aggregation) trong calibration.json
    video_defective = max_score >= bottle_thresh
    abn_ratio = (abnormal_count / inspectable_count * 100.0) if inspectable_count else 0.0
    print(f"[4/4] Hoàn tất trong {elapsed:.2f}s!")
    print(f"  - Tổng frame đọc: {frame_idx} | Frame đạt chuẩn ROI: {inspectable_count}")
    print(f"  - Frame vượt ngưỡng ({frame_thresh:.4f}): {abnormal_count}/{inspectable_count} ({abn_ratio:.1f}%)")
    print(f"  - Max score video: {max_score:.4f} (bottle_thresh = {bottle_thresh:.4f})")
    print(f"  - KẾT LUẬN VIDEO: {'DEFECTIVE (CÓ DỊ VẬT)' if video_defective else 'PASSED (ĐẠT CHUẨN)'}")
    print(f"  - Video output: {output_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ap.add_argument("--mode", choices=("raw", "roi"), default="raw")
    ap.add_argument("--out-width", type=int, default=1280)
    ap.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments" / "results" / "videos" / "side_rd_raw_demo.mp4",
    )
    args = ap.parse_args()
    run_demo(args.video, args.run_dir, args.output, mode=args.mode, out_width=args.out_width)
