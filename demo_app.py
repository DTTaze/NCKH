"""
Demo Nghiệm Thu NCKH 2026: Hệ thống Kiểm định Dị vật Chai Nước (Đầu vào Video).
Tập trung vào 2 luồng chính:
    1. Luồng Đáy chai (Cam 1 - Top-down): YOLOv8-seg + Sweet-Spot Top-3 + Mask-Aware PatchCore
    2. Luồng Mặt nước (Cam 2 - Angled 25°): YOLOv8-seg + Sweet-Spot Top-5 + Mask-Aware PatchCore
(Luồng thân chai / hông chai do nhóm khác xử lý riêng.)

Chạy ứng dụng:
    streamlit run demo_app.py
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision import models, transforms as T
except ImportError:
    torch = None  # type: ignore

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None  # type: ignore

from src.models.sweet_spot_inspector import CandidateFrame, SweetSpotInspector

ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"
DEMO_VIDEOS_DIR = ROOT / "data" / "demo_videos"
VIDEO_EXTS = (".mov", ".mp4", ".avi", ".mkv")

DEFAULT_PATHS = {
    "bottom_yolo": WEIGHTS_DIR / "bottle_bottom_yolov8n_seg.pt",
    "bottom_patchcore": WEIGHTS_DIR / "bottle_bottom_patchcore.pt",
    "water_yolo": WEIGHTS_DIR / "water_surface_yolov8n_seg.pt",
    "water_patchcore": WEIGHTS_DIR / "water_surface_patchcore.pt",
    "external_yolo": ROOT / "data" / "external" / "industrial_plastic_bottle" / "benchmarks" / "weights" / "best.pt",
}

STREAMS: Dict[str, Dict[str, Any]] = {
    "cam1": {
        "title": "Luồng 1 — Đáy chai (Top-down)",
        "subtitle": "Góc thẳng đứng từ trên xuống • Vùng chụp Sweet-Spot + Top-3 PatchCore",
        "view_type": "bottom",
        "default_top_k": 3,
        "yolo_key": "bottom_yolo",
        "patchcore_key": "bottom_patchcore",
        "fallback_dir": ROOT / "data" / "conveyor_belt_inspection" / "top_down_view",
    },
    "cam2": {
        "title": "Luồng 2 — Mặt nước (Angled 25°)",
        "subtitle": "Góc nghiêng 25° vào miệng chai • Vùng chụp Sweet-Spot + Top-5 PatchCore",
        "view_type": "water_surface",
        "default_top_k": 5,
        "yolo_key": "water_yolo",
        "patchcore_key": "water_patchcore",
        "fallback_dir": ROOT / "data" / "conveyor_belt_inspection" / "angled_view",
    },
}


# ---------------------------------------------------------------------------
# PatchCore Inference
# ---------------------------------------------------------------------------
class PatchCoreAdapter:
    def __init__(self, checkpoint_path: Path, device: str):
        assert torch is not None
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        backbone_name = ckpt.get("backbone_name", "wide_resnet50_2")
        if backbone_name == "wide_resnet50_2":
            self.backbone = models.wide_resnet50_2(weights=None).to(device).eval()
        else:
            self.backbone = models.resnet50(weights=None).to(device).eval()
        self.backbone.load_state_dict(ckpt["backbone_state_dict"])
        self.memory_bank = ckpt["memory_bank"].to(device).float()
        self.threshold = float(ckpt["threshold"])
        self.device = device
        self.features: Dict[str, Any] = {}
        self.backbone.layer2.register_forward_hook(lambda _m, _i, out: self.features.__setitem__("layer2", out))
        self.backbone.layer3.register_forward_hook(lambda _m, _i, out: self.features.__setitem__("layer3", out))
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)
        self.preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def predict(self, crop_rgb: np.ndarray, crop_mask: Optional[np.ndarray] = None) -> Tuple[float, np.ndarray]:
        assert torch is not None
        with torch.inference_mode():
            x = self.preprocess(crop_rgb).unsqueeze(0).to(self.device)
            self.features.clear()
            with torch.autocast(device_type="cuda", enabled=self.device.startswith("cuda")):
                self.backbone(x)
            f2 = self.pool(self.features["layer2"].float())
            f3 = self.pool(self.features["layer3"].float())
            f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
            patches = torch.cat([f2, f3], dim=1).permute(0, 2, 3, 1).reshape(-1, self.memory_bank.shape[1])
            dists = [torch.cdist(chunk, self.memory_bank).min(dim=1).values for chunk in patches.split(1024)]
            score_map = torch.cat(dists).view(1, 1, *f2.shape[-2:])
            score_map = F.interpolate(score_map, size=(224, 224), mode="bilinear", align_corners=False)
            anomaly_map = score_map[0, 0].cpu().numpy()
            if crop_mask is not None:
                m_224 = (cv2.resize(crop_mask, (224, 224), interpolation=cv2.INTER_NEAREST) > 127).astype(np.float32)
                anomaly_map = anomaly_map * m_224
            score = float(anomaly_map.max())
            heatmap = cv2.GaussianBlur(anomaly_map, (0, 0), sigmaX=4, sigmaY=4)
            if crop_mask is not None:
                heatmap = heatmap * m_224
            return score, heatmap


@st.cache_resource(show_spinner="Đang nạp mô hình...")
def load_models(requested_device: str = "auto") -> Dict[str, Any]:
    cuda_ok = torch is not None and torch.cuda.is_available()
    notes: List[str] = []
    if requested_device == "cpu":
        device = "cpu"
    elif requested_device == "cuda":
        if cuda_ok:
            device = "cuda"
        else:
            device = "cpu"
            notes.append("Không phát hiện GPU CUDA khả dụng (PyTorch hiện tại là bản CPU hoặc chưa có driver CUDA) → tự động chuyển về CPU.")
    else:
        device = "cuda" if cuda_ok else "cpu"

    gpu_name = torch.cuda.get_device_name(0) if (device == "cuda" and cuda_ok) else None
    loaded: Dict[str, Any] = {"device": device, "gpu_name": gpu_name, "notes": notes}

    if YOLO is not None:
        if DEFAULT_PATHS["bottom_yolo"].exists():
            m = YOLO(str(DEFAULT_PATHS["bottom_yolo"]))
            m.to(device)
            m.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640, device=device, verbose=False)
            loaded["bottom_yolo"] = m
        else:
            loaded["notes"].append(f"Thiếu {DEFAULT_PATHS['bottom_yolo'].name}")

        if DEFAULT_PATHS["water_yolo"].exists():
            m = YOLO(str(DEFAULT_PATHS["water_yolo"]))
            m.to(device)
            m.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640, device=device, verbose=False)
            loaded["water_yolo"] = m
        elif DEFAULT_PATHS["external_yolo"].exists():
            m = YOLO(str(DEFAULT_PATHS["external_yolo"]))
            m.to(device)
            m.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640, device=device, verbose=False)
            loaded["water_yolo"] = m
            loaded["notes"].append("Mặt nước dùng tạm weights/best.pt (chưa có water_surface_yolov8n_seg.pt)")

    if torch is not None:
        if DEFAULT_PATHS["bottom_patchcore"].exists():
            loaded["bottom_patchcore"] = PatchCoreAdapter(DEFAULT_PATHS["bottom_patchcore"], device)
        else:
            loaded["notes"].append("Đáy chai chưa có bottle_bottom_patchcore.pt → dùng bộ chấm điểm ROI cục bộ")

        if DEFAULT_PATHS["water_patchcore"].exists():
            loaded["water_patchcore"] = PatchCoreAdapter(DEFAULT_PATHS["water_patchcore"], device)
        else:
            loaded["notes"].append("Mặt nước chưa có water_surface_patchcore.pt → dùng bộ chấm điểm ROI cục bộ")

    return loaded


# ---------------------------------------------------------------------------
# Tiện ích đọc & quản lý Video đầu vào
# ---------------------------------------------------------------------------
def load_video_frames(
    video_path: Path,
    stride: int = 3,
    max_frames: int = 120,
    max_side: int = 960,
) -> List[np.ndarray]:
    """Đọc các khung hình từ video theo stride và giới hạn cạnh dài để phát mượt."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    frames: List[np.ndarray] = []
    idx = 0
    try:
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx % max(1, stride) == 0:
                h, w = frame.shape[:2]
                long_side = max(h, w)
                if max_side > 0 and long_side > max_side:
                    scale = max_side / float(long_side)
                    frame = cv2.resize(
                        frame,
                        (int(round(w * scale)), int(round(h * scale))),
                        interpolation=cv2.INTER_AREA,
                    )
                frames.append(frame)
            idx += 1
    finally:
        cap.release()
    return frames


@st.cache_data(show_spinner=False)
def list_demo_bottles() -> List[str]:
    if not DEMO_VIDEOS_DIR.exists():
        return []
    return sorted([p.name for p in DEMO_VIDEOS_DIR.iterdir() if p.is_dir()])


@st.cache_data(show_spinner=False)
def list_videos_for_stream(bottle_name: str, cam_id: str) -> List[str]:
    search_dirs: List[Path] = []
    if bottle_name:
        cam_dir = DEMO_VIDEOS_DIR / bottle_name / cam_id
        if cam_dir.exists():
            search_dirs.append(cam_dir)
    if not search_dirs:
        fb = STREAMS[cam_id]["fallback_dir"]
        if fb.exists():
            search_dirs.append(fb)

    files: List[str] = []
    for d in search_dirs:
        for p in sorted(d.rglob("*")):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
                files.append(str(p))
    return files


def infer_sweet_spot_video_view(
    frames_bgr: List[np.ndarray],
    yolo_model: Any,
    patchcore_model: Optional[PatchCoreAdapter],
    device: str,
    view_type: str,
    sweet_spot_x: Tuple[float, float] = (0.25, 0.75),
    sweet_spot_y: Tuple[float, float] = (0.20, 0.80),
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    inspector = SweetSpotInspector(
        view_type=view_type,
        sweet_spot_x=sweet_spot_x,
        sweet_spot_y=sweet_spot_y,
        top_k=top_k,
    )
    return inspector.inspect_frames(
        frames_bgr=frames_bgr,
        yolo_model=yolo_model,
        patchcore_model=patchcore_model,
        device=device,
    )


def save_uploaded_video(uploaded_file: Any, cam_id: str) -> Path:
    ext = Path(uploaded_file.name).suffix.lower() or ".mp4"
    tmp_dir = Path(tempfile.gettempdir()) / "nckh_demo_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_path = tmp_dir / f"{cam_id}_{uploaded_file.name}"
    if not out_path.name.lower().endswith(ext):
        out_path = out_path.with_suffix(ext)
    out_path.write_bytes(uploaded_file.getvalue())
    return out_path


# ---------------------------------------------------------------------------
# Hiển thị Kết quả & Phát Video Liên Tục Theo Băng Chuyền
# ---------------------------------------------------------------------------
def render_result_card(container: Any, cam_id: str, res: Optional[Dict[str, Any]]) -> None:
    with container.container(border=True):
        st.markdown(f"**{STREAMS[cam_id]['title']}**")
        if res is None:
            st.caption("Chờ kết quả phân tích...")
            return

        if res.get("status") == "ERROR":
            badge = "**ERROR**"
        elif res["is_abnormal"]:
            badge = "**DEFECTIVE (CÓ DỊ VẬT)**"
        else:
            badge = "**PASSED (ĐẠT CHUẨN)**"

        st.markdown(
            f"{badge} | Score: `{res['score']}` (ngưỡng `{res['threshold']}`) | `{res['latency_ms']} ms`"
        )
        vid_tag = f"Video: `{res['video_name']}` • " if res.get("video_name") else ""
        st.caption(vid_tag + f"{res['engine']}" + (f" • {res['detail']}" if "detail" in res else ""))

        c_img1, c_img2 = st.columns(2)
        if res.get("vis_rgb") is not None:
            c_img1.image(res["vis_rgb"], caption="Khung hình vùng chụp (Sweet-Spot)", use_container_width=True)
        if res.get("heat_rgb") is not None:
            c_img2.image(res["heat_rgb"], caption="Heatmap Định vị Dị vật", use_container_width=True)

        cards = res.get("selected_cards") or []
        if cards:
            with st.expander(f"Xem Top-{len(cards)} khung hình Sweet-Spot đã chọn", expanded=False):
                card_cols = st.columns(len(cards))
                for c_col, card in zip(card_cols, cards):
                    c_col.image(
                        card["overlay_rgb"],
                        caption=f"f#{card['frame_idx']} | s={card['score']}",
                        use_container_width=True,
                    )


def render_overall_banner(banner_slot: Any, results: Dict[str, Dict[str, Any]]) -> None:
    if not results:
        banner_slot.empty()
        return
    any_defect = any(r.get("is_abnormal") for r in results.values())
    done_count = len(results)
    if any_defect:
        banner_slot.error(f"KẾT LUẬN: **DEFECTIVE (PHÁT HIỆN DỊ VẬT)** — Đã kiểm tra {done_count}/2 luồng")
    elif done_count == 2:
        banner_slot.success("KẾT LUẬN: **PASSED (ĐẠT CHUẨN 2/2 LUỒNG)**")
    else:
        banner_slot.warning(f"Đang kiểm tra ({done_count}/2 luồng đã có kết quả, chưa phát hiện dị vật).")


def stream_and_inspect(
    cam_ids: List[str],
    selected_paths: Dict[str, Optional[Path]],
    models_bundle: Dict[str, Any],
    live_slots: Dict[str, Any],
    live_status_slots: Dict[str, Any],
    result_slots: Dict[str, Any],
    banner_slot: Any,
    stride: int,
    max_frames: int,
    max_side: int,
    sweet_spot_x: Tuple[float, float],
    sweet_spot_y: Tuple[float, float],
    top_k_bottom: int,
    top_k_water: int,
    frame_delay: float,
) -> None:
    """Phát video liên tục qua băng chuyền, vẽ vùng chụp Sweet-Spot live và trả kết quả ngay khi chai đi qua."""
    states: Dict[str, Dict[str, Any]] = {}
    for cid in cam_ids:
        vp = selected_paths[cid]
        if vp is None or not vp.exists():
            continue
        frames = load_video_frames(vp, stride=stride, max_frames=max_frames, max_side=max_side)
        if not frames:
            res = {
                "status": "ERROR",
                "is_abnormal": False,
                "score": 0.0,
                "threshold": 0.55,
                "seg_conf": 0.0,
                "latency_ms": 0.0,
                "engine": "SweetSpotInspector",
                "vis_rgb": None,
                "heat_rgb": None,
                "detail": f"Không đọc được khung hình từ video: {vp.name}",
                "video_name": vp.name,
            }
            st.session_state["results"][cid] = res
            render_result_card(result_slots[cid], cid, res)
            continue

        cfg = STREAMS[cid]
        tk = top_k_bottom if cid == "cam1" else top_k_water
        states[cid] = {
            "video_name": vp.name,
            "frames": frames,
            "inspector": SweetSpotInspector(
                view_type=cfg["view_type"],
                sweet_spot_x=sweet_spot_x,
                sweet_spot_y=sweet_spot_y,
                top_k=tk,
            ),
            "yolo": models_bundle.get(cfg["yolo_key"]),
            "patchcore": models_bundle.get(cfg["patchcore_key"]),
            "in_zone": [],
            "all_cands": [],
            "entered_zone": False,
            "exited_streak": 0,
            "finalized": False,
            "t0": time.perf_counter(),
        }

    if not states:
        return

    max_len = max(len(s["frames"]) for s in states.values())
    device = models_bundle["device"]
    replay_buffer: Dict[str, List[bytes]] = {cid: [] for cid in states.keys()}

    for idx in range(max_len):
        for cid, s in states.items():
            frames = s["frames"]
            if idx >= len(frames):
                continue

            frame_bgr = frames[idx]
            inspector: SweetSpotInspector = s["inspector"]

            if not s["finalized"]:
                cand: Optional[CandidateFrame] = inspector.process_single_frame(
                    idx, frame_bgr, s["yolo"], device=device
                )
                if cand is not None:
                    s["all_cands"].append(cand)
                    if cand.in_sweet_spot:
                        s["in_zone"].append(cand)
                        s["entered_zone"] = True
                        s["exited_streak"] = 0
                    elif s["entered_zone"]:
                        s["exited_streak"] += 1
                elif s["entered_zone"]:
                    s["exited_streak"] += 1

                # Khi chai đã đi qua vùng chụp (thu đủ Top-K và rời khỏi vùng chụp) -> Chấm điểm ngay!
                should_finalize = (
                    s["entered_zone"]
                    and len(s["in_zone"]) >= inspector.top_k
                    and s["exited_streak"] >= 2
                ) or (idx == len(frames) - 1)

                if should_finalize:
                    res = inspector.finalize_candidates(
                        total_frames=idx + 1,
                        in_zone_candidates=s["in_zone"],
                        all_detected_candidates=s["all_cands"],
                        patchcore_model=s["patchcore"],
                        t0=s["t0"],
                        fallback_frame_bgr=frames[len(frames) // 2],
                    )
                    res["video_name"] = s["video_name"]
                    s["finalized"] = True
                    s["result"] = res
                    st.session_state["results"][cid] = res
                    render_result_card(result_slots[cid], cid, res)
                    render_overall_banner(banner_slot, st.session_state["results"])

                verdict_txt = None
                is_abn = None
                if s["finalized"]:
                    is_abn = s["result"]["is_abnormal"]
                    verdict_txt = f"{s['result']['status']} | s={s['result']['score']}"
                live_rgb = inspector.draw_live_frame(
                    frame_bgr,
                    cand,
                    captured_count=len(s["in_zone"]),
                    verdict_text=verdict_txt,
                    is_abnormal=is_abn,
                )
            else:
                # Đã có kết quả -> vẫn tiếp tục phát mượt phần còn lại của video
                res = s["result"]
                live_rgb = inspector.draw_live_frame(
                    frame_bgr,
                    None,
                    captured_count=len(s["in_zone"]),
                    verdict_text=f"{res['status']} | s={res['score']}",
                    is_abnormal=res["is_abnormal"],
                )

            ok_enc, enc_buf = cv2.imencode(
                ".jpg",
                cv2.cvtColor(live_rgb, cv2.COLOR_RGB2BGR),
                [int(cv2.IMWRITE_JPEG_QUALITY), 85],
            )
            if ok_enc:
                replay_buffer[cid].append(enc_buf.tobytes())

            live_slots[cid].image(live_rgb, use_container_width=True)
            live_status_slots[cid].caption(
                f"Frame {idx + 1}/{len(frames)} • Đã bắt trong vùng chụp: **{len(s['in_zone'])}** frame"
            )

        if frame_delay > 0:
            time.sleep(frame_delay)

    for cid, buf in replay_buffer.items():
        if buf:
            st.session_state["replay_frames"][cid] = buf

    if any(replay_buffer.values()):
        st.rerun()


def replay_saved_videos(
    replay_frames: Dict[str, List[bytes]],
    live_slots: Dict[str, Any],
    live_status_slots: Dict[str, Any],
    replay_delay: float,
) -> None:
    """Phát lại video đã chạy kiểm định (không cần chạy lại suy luận AI)."""
    active_cids = [cid for cid in ("cam1", "cam2") if replay_frames.get(cid)]
    if not active_cids:
        return
    max_len = max(len(replay_frames[cid]) for cid in active_cids)
    for idx in range(max_len):
        for cid in active_cids:
            buf = replay_frames[cid]
            if idx < len(buf):
                live_slots[cid].image(buf[idx], use_container_width=True)
                live_status_slots[cid].caption(f"Replay Frame {idx + 1}/{len(buf)}")
        if replay_delay > 0:
            time.sleep(replay_delay)


# ---------------------------------------------------------------------------
# Giao diện Streamlit
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Demo Kiểm Định Chai Nước — Đáy chai & Mặt nước", layout="wide")
    st.title("Demo Kiểm Định Dị Vật Chai Nước (Băng Chuyền Video)")
    st.caption(
        "Video chạy liên tục qua **Vùng chụp (Sweet-Spot)** và tự động khoanh định vị dị vật ngay khi chai đi qua. "
        "Tập trung 2 luồng **Đáy chai** & **Mặt nước** (luồng thân chai xử lý riêng)."
    )

    if "results" not in st.session_state:
        st.session_state["results"] = {}
    if "replay_frames" not in st.session_state:
        st.session_state["replay_frames"] = {}

    with st.sidebar:
        st.header("Cấu hình")
        device_label = st.selectbox(
            "Thiết bị chạy AI",
            options=["GPU (CUDA)", "Tự động (Ưu tiên GPU)", "CPU"],
            index=0,
        )
        req_device = "cuda" if device_label.startswith("GPU") else ("cpu" if device_label == "CPU" else "auto")

    models_bundle = load_models(req_device)

    with st.sidebar:
        if models_bundle.get("gpu_name"):
            st.success(f"Thiết bị suy luận: **CUDA ({models_bundle['gpu_name']})**")
        else:
            st.info(f"Thiết bị suy luận: **{models_bundle['device'].upper()}**")
        if models_bundle["notes"]:
            for note in models_bundle["notes"]:
                st.warning(note)

        input_source = st.radio(
            "Nguồn video đầu vào",
            ["Video demo trong dự án (data/demo_videos)", "Tải video từ máy (Upload)"],
        )

        bottles = list_demo_bottles()
        selected_bottle = ""
        if input_source.startswith("Video demo") and bottles:
            selected_bottle = st.selectbox(
                "Chọn bộ video chai",
                options=bottles,
                format_func=lambda b: f"{b} (data/demo_videos/{b})",
            )

        with st.expander("Tham số Vùng chụp & Phát video", expanded=False):
            sweet_spot_x = st.slider("Vùng chụp X (tỉ lệ)", 0.10, 0.90, (0.25, 0.75), 0.05)
            sweet_spot_y = st.slider("Vùng chụp Y (tỉ lệ)", 0.10, 0.90, (0.20, 0.80), 0.05)
            top_k_bottom = st.slider("Top-K Đáy chai (Cam 1)", 1, 7, 3, 1)
            top_k_water = st.slider("Top-K Mặt nước (Cam 2)", 1, 9, 5, 1)
            clip_stride = st.slider("Stride lấy mẫu frame", 1, 8, 3, 1)
            max_frames = st.slider("Số frame tối đa mỗi video", 20, 180, 90, 10)
            max_side = st.select_slider("Độ phân giải phát (cạnh dài px)", options=[640, 800, 960, 1280], value=960)
            frame_delay = st.slider("Độ trễ giữa các frame (giây)", 0.0, 0.10, 0.0, 0.01)

        if st.button("Xóa kết quả hiện tại", use_container_width=True):
            st.session_state["results"] = {}
            st.session_state["replay_frames"] = {}
            st.rerun()

    # Khu vực 1: Chọn Video đầu vào
    st.subheader("1. Chọn Video Đầu Vào")
    col_in1, col_in2 = st.columns(2)
    selected_paths: Dict[str, Optional[Path]] = {"cam1": None, "cam2": None}
    run_single: Optional[str] = None

    for cam_id, col in [("cam1", col_in1), ("cam2", col_in2)]:
        cfg = STREAMS[cam_id]
        with col:
            with st.container(border=True):
                st.markdown(f"**{cfg['title']}**")
                st.caption(cfg["subtitle"])

                if input_source.startswith("Video demo"):
                    vid_list = list_videos_for_stream(selected_bottle, cam_id)
                    if vid_list:
                        chosen = st.selectbox(
                            f"Chọn video {cam_id}",
                            options=vid_list,
                            format_func=lambda p: Path(p).name,
                            key=f"select_{cam_id}",
                        )
                        selected_paths[cam_id] = Path(chosen)
                    else:
                        st.warning(f"Không tìm thấy video cho {cam_id}.")
                else:
                    uploaded = st.file_uploader(
                        f"Tải video cho {cfg['title']}",
                        type=[e.lstrip(".") for e in VIDEO_EXTS],
                        key=f"upload_{cam_id}",
                    )
                    if uploaded is not None:
                        selected_paths[cam_id] = save_uploaded_video(uploaded, cam_id)

                if st.button(f"Phát & Kiểm định riêng {cam_id.upper()}", key=f"run_{cam_id}", use_container_width=True):
                    run_single = cam_id

    run_both = st.button("Phát băng chuyền & Kiểm định cả 2 luồng", type="primary", use_container_width=True)

    # Khu vực 2: Luồng Phát Video Trực Tiếp Qua Vùng Chụp
    st.divider()
    col_h2, col_replay = st.columns([3, 1])
    with col_h2:
        st.subheader("2. Băng Chuyền Trực Tiếp & Vùng Chụp (Sweet-Spot)")
    has_replay = any(st.session_state["replay_frames"].get(c) for c in ("cam1", "cam2"))
    with col_replay:
        replay_btn = st.button(
            "Replay video đã chạy",
            disabled=not has_replay,
            use_container_width=True,
            key="btn_replay_video",
        )

    col_live1, col_live2 = st.columns(2)
    live_slots: Dict[str, Any] = {}
    live_status_slots: Dict[str, Any] = {}
    for cam_id, col in [("cam1", col_live1), ("cam2", col_live2)]:
        with col:
            st.markdown(f"**{STREAMS[cam_id]['title']}**")
            live_slots[cam_id] = st.empty()
            live_status_slots[cam_id] = st.empty()
            if not run_both and run_single != cam_id and not replay_btn:
                buf = st.session_state["replay_frames"].get(cam_id)
                if buf:
                    live_slots[cam_id].image(buf[-1], use_container_width=True)
                    live_status_slots[cam_id].caption(f"Đã lưu {len(buf)} frame — bấm **Replay video đã chạy** để phát lại.")
                else:
                    live_slots[cam_id].info("Nhấn nút phát để xem video chạy qua vùng chụp Sweet-Spot.")

    # Khu vực 3: Kết quả & Heatmap Định vị Dị vật
    st.divider()
    st.subheader("3. Kết quả Nhận diện & Định vị Dị vật")
    banner_slot = st.empty()
    render_overall_banner(banner_slot, st.session_state["results"])

    col_res1, col_res2 = st.columns(2)
    result_slots = {"cam1": col_res1.empty(), "cam2": col_res2.empty()}
    for cid in ("cam1", "cam2"):
        render_result_card(result_slots[cid], cid, st.session_state["results"].get(cid))

    # Thực thi phát & kiểm định trực tiếp nếu người dùng bấm nút
    if run_both or run_single is not None:
        target_cams = ["cam1", "cam2"] if run_both else [run_single]  # type: ignore[list-item]
        stream_and_inspect(
            cam_ids=target_cams,
            selected_paths=selected_paths,
            models_bundle=models_bundle,
            live_slots=live_slots,
            live_status_slots=live_status_slots,
            result_slots=result_slots,
            banner_slot=banner_slot,
            stride=clip_stride,
            max_frames=max_frames,
            max_side=max_side,
            sweet_spot_x=sweet_spot_x,
            sweet_spot_y=sweet_spot_y,
            top_k_bottom=top_k_bottom,
            top_k_water=top_k_water,
            frame_delay=frame_delay,
        )
    elif replay_btn and has_replay:
        replay_saved_videos(
            replay_frames=st.session_state["replay_frames"],
            live_slots=live_slots,
            live_status_slots=live_status_slots,
            replay_delay=frame_delay if frame_delay > 0 else 0.03,
        )


if __name__ == "__main__":
    main()
