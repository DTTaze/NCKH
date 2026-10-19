"""
Pipeline chọn và cắt LIQUID ROI động theo từng frame:
1. Tự động detect Bottle ROI theo từng frame của video (bám theo chai di chuyển trên băng chuyền).
2. Cắt Bottle ROI trên một frame mẫu đại diện và mở giao diện cho người dùng kéo chuột
   chọn LIQUID ROI bên trong thân chai (1 lần duy nhất).
3. Tự động ánh xạ Liquid ROI tương đối cho TẤT CẢ các frame có chai.
4. Lưu tọa độ frame-by-frame [bottle_bbox, liquid_bbox] ra file JSON.
5. Xuất video MP4 preview chất lượng cao chỉ chứa vùng Liquid ROI bám theo chai.
"""

import cv2
import json
import shutil
import sys
import numpy as np
from pathlib import Path

# Import detector từ src
from ..bottle_detector import BottleDetector, build_background


# =========================
# CẤU HÌNH (CONFIG)
# =========================

BASE_DIR = Path(__file__).resolve().parents[1]

# Thư mục dataset video
DEFAULT_INPUT_DIR = Path(r"D:\Documents\Documents\ABKTTeam\NCKH\NCKH\data\conveyor-belt_videos")

# File JSON lưu cấu hình tỉ lệ ROI của từng video
CONFIG_JSON_PATH = BASE_DIR.parent / "output" / "coordinates" / "liquid_relative_config.json"

# File JSON lưu chi tiết tọa độ từng frame
FRAME_COORDS_DIR = BASE_DIR.parent / "output" / "coordinates"

# Thư mục xuất video preview MP4 đã crop Liquid ROI
OUTPUT_DIR = BASE_DIR.parent / "output" / "liquid_tracked_mp4"

# ========================================================
# CẤU HÌNH BOTTLE ROI (KHỚP CHÍNH XÁC motion_diff_bottle_bbox_v4.1)
# ========================================================
PROCESS_SCALE = 0.50
FRAME_LAG = 5
GAUSSIAN_BLUR = 5
MOTION_THRESHOLD = 18
MIN_MOTION_AREA_RATIO = 0.00035
SCAN_TOP_RATIO = 0.20           # Bỏ qua 20% phía trên frame
SCAN_BOTTOM_RATIO = 0.18        # Bỏ qua 18% phía dưới frame (băng chuyền)
BACKGROUND_SAMPLE_COUNT = 25    # Số frame lấy mẫu tạo background
BACKGROUND_THRESHOLD = 22
BBOX_PADDING_X = 0.05           # Mở rộng ngang thân chai 5%
BBOX_PADDING_Y = 0.06           # Mở rộng dọc thân chai 6%
SMOOTH_ALPHA = 0.35
MAX_MISSED_FRAMES = 8
DEBUG_SEARCH_SECONDS = 8.0      # Thời gian tối đa tìm frame mẫu chai
SKIP_INITIAL_SECONDS = 4.0      # Bỏ qua 1 giây đầu ở mỗi video (tránh lúc chai đứng im hoặc chỉ có nửa chai)

# Kích thước tối thiểu của Bottle ROI trên frame gốc
# (Tránh bắt nhầm khi chỉ có mặt nước dao động/gợn sóng trong khi cả chai đứng yên)
MIN_BOTTLE_WIDTH = 300          # Chiều rộng tối thiểu của chai (pixel trên frame gốc)
MIN_BOTTLE_HEIGHT = 800         # Chiều cao tối thiểu của chai (pixel trên frame gốc)

# Cài đặt hiển thị chọn ROI trên Bottle
PREVIEW_MAX_BOTTLE_HEIGHT = 850
SKIP_EXISTING = True


def load_config(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Không đọc được config: {e}")
        return {}


def save_config(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


def find_videos(input_dir: Path):
    if not input_dir.exists():
        return []
    files = list(input_dir.rglob("*.MOV")) + list(input_dir.rglob("*.mov"))
    files += list(input_dir.rglob("*.mp4")) + list(input_dir.rglob("*.MP4"))
    unique = {str(f.resolve()).lower(): f for f in files}
    return sorted(unique.values(), key=lambda p: str(p.relative_to(input_dir)).lower())


def select_liquid_roi_on_bottle(bottle_crop: np.ndarray, video_name: str):
    """
    Hiển thị ảnh crop riêng của chai nước (Bottle ROI) và cho phép người dùng
    kéo chuột chọn vùng chất lỏng bên trong thân chai.
    """
    bh, bw = bottle_crop.shape[:2]

    # Scale để vừa tầm mắt trên màn hình nếu chai quá cao
    scale = min(1.0, PREVIEW_MAX_BOTTLE_HEIGHT / float(bh))
    if scale < 1.0:
        display_img = cv2.resize(bottle_crop, (int(bw * scale), int(bh * scale)), interpolation=cv2.INTER_AREA)
    else:
        display_img = bottle_crop.copy()

    win_title = f"CHON LIQUID ROI BEN TRONG THAN CHAI: {video_name}"
    print()
    print("------------------------------------------------------------")
    print(f"Đang mở Bottle ROI của video: {video_name}")
    print("HƯỚNG DẪN:")
    print(" - Dùng chuột KÉO CHỌN VÙNG CHẤT LỎNG BÊN TRONG THÂN CHAI.")
    print(" - BỎ: nắp chai, mặt nước, đáy chai và thành viền vỏ nhựa hai bên.")
    print(" - Nhấn phím ENTER hoặc SPACE để XÁC NHẬN.")
    print(" - Nhấn phím 'C' hoặc ESC để HỦY / BỎ QUA video này.")
    print("------------------------------------------------------------")

    roi = cv2.selectROI(win_title, display_img, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    px, py, pw, ph = roi
    if pw <= 0 or ph <= 0:
        return None

    # Quy đổi ngược về kích thước thật của Bottle crop
    rx = int(round(px / scale))
    ry = int(round(py / scale))
    rw = int(round(pw / scale))
    rh = int(round(ph / scale))

    # Đảm bảo không vượt quá biên thân chai
    rx = max(0, min(rx, bw - 1))
    ry = max(0, min(ry, bh - 1))
    rw = min(rw, bw - rx)
    rh = min(rh, bh - ry)

    # Tính tỉ lệ tương đối so với thân chai (0.0 đến 1.0)
    rel_x = rx / float(bw)
    rel_y = ry / float(bh)
    rel_w = rw / float(bw)
    rel_h = rh / float(bh)

    return {
        "abs_in_sample": {"x": rx, "y": ry, "w": rw, "h": rh},
        "relative": {
            "rel_x": round(rel_x, 4),
            "rel_y": round(rel_y, 4),
            "rel_w": round(rel_w, 4),
            "rel_h": round(rel_h, 4),
        },
        "margins": {
            "top_ratio": round(rel_y, 4),
            "bottom_ratio": round(1.0 - (rel_y + rel_h), 4),
            "left_ratio": round(rel_x, 4),
            "right_ratio": round(1.0 - (rel_x + rel_w), 4),
        },
    }


def process_video_pipeline(video_path: Path, input_dir: Path, global_config: dict):
    rel_str = str(video_path.relative_to(input_dir)).replace("\\", "/")
    out_dir_video = OUTPUT_DIR / Path(rel_str).parent
    out_mp4_path = out_dir_video / f"{video_path.stem}_liquid_tracked.mp4"
    rel_config = global_config.get(rel_str)

    # Bỏ qua nếu đã có cấu hình trong JSON VÀ video MP4 đầu ra đã tồn tại
    if SKIP_EXISTING and rel_config is not None and out_mp4_path.exists():
        print()
        print("=" * 65)
        print(f"BỎ QUA: {rel_str}")
        print(f"-> Đã có cấu hình Liquid ROI và video đầu ra đã tồn tại:")
        print(f"   + Config : {CONFIG_JSON_PATH.name}")
        print(f"   + Video  : {out_mp4_path.name}")
        print("=" * 65)
        return True

    print()
    print("=" * 65)
    print(f"XỬ LÝ: {rel_str}")
    print("=" * 65)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Không mở được {video_path}")
        return False

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Resolution gốc: {w}x{h} | FPS: {fps:.2f} | Tổng frames: {total_frames}")

    # 1. Khởi tạo BottleDetector theo đúng thông số notebook motion_diff_bottle_bbox_v4.1
    print("Đang tạo Background reference...")
    bg = build_background(video_path, sample_count=BACKGROUND_SAMPLE_COUNT, scale=PROCESS_SCALE)
    detector = BottleDetector(
        w, h, bg,
        process_scale=PROCESS_SCALE,
        frame_lag=FRAME_LAG,
        gaussian_blur=GAUSSIAN_BLUR,
        motion_threshold=MOTION_THRESHOLD,
        min_motion_area_ratio=MIN_MOTION_AREA_RATIO,
        scan_top_ratio=SCAN_TOP_RATIO,
        scan_bottom_ratio=SCAN_BOTTOM_RATIO,
        background_threshold=BACKGROUND_THRESHOLD,
        bbox_padding_x=BBOX_PADDING_X,
        bbox_padding_y=BBOX_PADDING_Y,
        smooth_alpha=SMOOTH_ALPHA,
        max_missed_frames=MAX_MISSED_FRAMES,
        min_bottle_width=MIN_BOTTLE_WIDTH,
        min_bottle_height=MIN_BOTTLE_HEIGHT,
    )

    # 2. Tìm frame mẫu có chai ổn định (quét tuần tự từ frame 0 giống show_debug trong notebook)
    sample_frame = None
    sample_bottle_box = None
    sample_idx = -1

    # Kiểm tra xem video đã có cấu hình ROI tương đối trước đó chưa
    rel_config = global_config.get(rel_str)
    skip_frame_threshold = int(round(fps * SKIP_INITIAL_SECONDS))

    if rel_config is None or not SKIP_EXISTING:
        print(f"Đang quét video tuần tự để lấy mẫu Bottle ROI (bỏ qua {SKIP_INITIAL_SECONDS}s đầu)...")
        max_search = int(fps * DEBUG_SEARCH_SECONDS)
        for idx in range(max_search):
            ok, frame = cap.read()
            if not ok:
                break
            bbox, d = detector.process(frame)
            # Bỏ qua các frame trong thời gian đầu (tránh chai đứng im hoặc chỉ có 1 nửa chai)
            if idx < skip_frame_threshold:
                continue
            if bbox is not None and d.get("raw") is not None:
                bx, by, bw, bh = bbox
                sample_bottle_box = [bx, by, bw, bh]
                sample_frame = frame[by : by + bh, bx : bx + bw]
                sample_idx = idx
                break

        if sample_frame is None:
            print("-> Không tìm thấy chai nước hợp lệ trong video để chọn ROI.")
            cap.release()
            return False

        print(f"-> Đã bắt được Bottle ROI tại Frame {sample_idx}: bbox={sample_bottle_box} [x, y, w, h]")
        # Cho người dùng kéo chọn Liquid ROI trên thân chai
        roi_res = select_liquid_roi_on_bottle(sample_frame, video_path.name)
        if roi_res is None:
            print("-> Đã hủy chọn ROI cho video này.")
            cap.release()
            return False

        rel_config = roi_res["relative"]
        global_config[rel_str] = {
            "relative": rel_config,
            "margins": roi_res["margins"],
            "sample_frame": sample_idx,
            "sample_bottle_box": sample_bottle_box,
        }
        save_config(global_config, CONFIG_JSON_PATH)
        print(f"-> Đã lưu cấu hình Liquid ROI cho: {rel_str}")
    else:
        print(f"-> Đã có cấu hình Liquid ROI trong JSON: {rel_config['relative']}")
        rel_config = rel_config["relative"]

    rel_x = rel_config["rel_x"]
    rel_y = rel_config["rel_y"]
    rel_w = rel_config["rel_w"]
    rel_h = rel_config["rel_h"]

    # 3. Quét toàn bộ video theo từng frame, trích xuất Bottle ROI và Liquid ROI
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    out_dir_video = OUTPUT_DIR / Path(rel_str).parent
    out_dir_video.mkdir(parents=True, exist_ok=True)
    out_mp4_path = out_dir_video / f"{video_path.stem}_liquid_tracked.mp4"

    # Chuẩn bị lưu JSON chuỗi tọa độ
    frame_coords = []
    liquid_crops = []

    # Reset detector cho vòng quét đầy đủ
    detector = BottleDetector(
        w, h, bg,
        process_scale=PROCESS_SCALE,
        frame_lag=FRAME_LAG,
        gaussian_blur=GAUSSIAN_BLUR,
        motion_threshold=MOTION_THRESHOLD,
        min_motion_area_ratio=MIN_MOTION_AREA_RATIO,
        scan_top_ratio=SCAN_TOP_RATIO,
        scan_bottom_ratio=SCAN_BOTTOM_RATIO,
        background_threshold=BACKGROUND_THRESHOLD,
        bbox_padding_x=BBOX_PADDING_X,
        bbox_padding_y=BBOX_PADDING_Y,
        smooth_alpha=SMOOTH_ALPHA,
        max_missed_frames=MAX_MISSED_FRAMES,
        min_bottle_width=MIN_BOTTLE_WIDTH,
        min_bottle_height=MIN_BOTTLE_HEIGHT,
    )

    for f_idx in range(total_frames):
        ok, frame = cap.read()
        if not ok:
            break

        # Luôn chạy detector.process để duy trì frame lag và background subtraction liên tục
        bbox, _ = detector.process(frame)

        # Bỏ qua các frame trong 1 giây đầu khi cắt Liquid ROI
        if f_idx < skip_frame_threshold:
            frame_coords.append({
                "frame_id": f_idx,
                "has_bottle": False,
                "bottle_bbox": None,
                "liquid_bbox": None,
                "skipped": True,
                "note": "skipped_initial_second",
            })
            continue

        if bbox is not None:
            bx, by, bw, bh = bbox
            bottle_box_orig = [bx, by, bx + bw, by + bh]

            # Tính tọa độ Liquid ROI tương đối trên frame gốc của frame này
            lx1 = int(round(bx + bw * rel_x))
            ly1 = int(round(by + bh * rel_y))
            lw = int(round(bw * rel_w))
            lh = int(round(bh * rel_h))
            lx2 = lx1 + lw
            ly2 = ly1 + lh

            # Giới hạn trong biên frame gốc
            lx1 = max(0, min(lx1, w - 1))
            ly1 = max(0, min(ly1, h - 1))
            lx2 = max(lx1 + 1, min(lx2, w))
            ly2 = max(ly1 + 1, min(ly2, h))

            liquid_box_orig = [lx1, ly1, lx2, ly2]

            # Cắt ảnh Liquid ROI của frame này
            crop_liquid = frame[ly1:ly2, lx1:lx2]
            if crop_liquid.size > 0:
                liquid_crops.append(crop_liquid)

            frame_coords.append({
                "frame_id": f_idx,
                "has_bottle": True,
                "bottle_bbox": bottle_box_orig,
                "liquid_bbox": liquid_box_orig,
            })
        else:
            frame_coords.append({
                "frame_id": f_idx,
                "has_bottle": False,
                "bottle_bbox": None,
                "liquid_bbox": None,
            })

    cap.release()

    # 4. Lưu file JSON tọa độ của video này
    json_path = FRAME_COORDS_DIR / f"{video_path.stem}_frame_rois.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({
            "video": rel_str,
            "resolution": [w, h],
            "fps": fps,
            "total_frames": total_frames,
            "skipped_initial_seconds": SKIP_INITIAL_SECONDS,
            "skipped_initial_frames": skip_frame_threshold,
            "detected_frames": len(liquid_crops),
            "relative_liquid_margins": global_config[rel_str]["margins"],
            "frames": frame_coords,
        }, f, indent=2)
    print(f"-> [Saved JSON] Đã lưu tọa độ từng frame: {json_path}")

    # 5. Xuất video MP4 chứa các Liquid ROI bám theo chai
    if liquid_crops:
        # Chuẩn hóa kích thước frame đầu ra (lấy kích thước median để tránh rung giật)
        med_w = int(np.median([c.shape[1] for c in liquid_crops]))
        med_h = int(np.median([c.shape[0] for c in liquid_crops]))
        med_w -= med_w % 2
        med_h -= med_h % 2

        writer = cv2.VideoWriter(
            str(out_mp4_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (med_w, med_h),
        )

        for crop in liquid_crops:
            if crop.shape[:2] != (med_h, med_w):
                crop_res = cv2.resize(crop, (med_w, med_h), interpolation=cv2.INTER_AREA)
            else:
                crop_res = crop
            writer.write(crop_res)

        writer.release()
        print(f"-> [Saved MP4] Đã xuất video Liquid ROI bám đuổi: {out_mp4_path}")
    else:
        print("-> Không có frame nào cắt được Liquid ROI.")

    return True


def main():
    print("=" * 65)
    print("PIPELINE: TRACK BOTTLE ROI -> CẮT LIQUID ROI THEO TỪNG FRAME")
    print("=" * 65)

    input_dir = DEFAULT_INPUT_DIR
    if len(sys.argv) > 1:
        custom = Path(sys.argv[1]).resolve()
        if custom.exists():
            input_dir = custom

    videos = find_videos(input_dir)
    if not videos:
        print(f"Không tìm thấy video nào trong {input_dir}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FRAME_COORDS_DIR.mkdir(parents=True, exist_ok=True)

    global_config = load_config(CONFIG_JSON_PATH)

    print(f"Tìm thấy {len(videos)} video cần xử lý.")
    print(f"Dataset root: {input_dir}")
    print(f"File config : {CONFIG_JSON_PATH}")
    print(f"Output MP4  : {OUTPUT_DIR}")

    for idx, vpath in enumerate(videos, start=1):
        process_video_pipeline(vpath, input_dir, global_config)

    print("\n" + "=" * 65)
    print("HOÀN TẤT TOÀN BỘ!")
    print(f"Tọa độ từng frame lưu tại: {FRAME_COORDS_DIR}")
    print(f"Video Liquid ROI lưu tại : {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
