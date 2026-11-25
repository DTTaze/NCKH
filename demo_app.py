"""
Demo Nghiệm Thu NCKH 2026: Hệ thống Kiểm định Dị vật Chai Nước 4 Góc Camera.
Thiết kế tối ưu cho 1 điện thoại (DroidCam USB) quay tuần tự 4 góc trên máy GPU local.

Chạy ứng dụng:
    streamlit run demo_app.py
"""

from __future__ import annotations

import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

from src.models.kinematic_detector import KinematicOpticalFlowDetector
from src.models.sweet_spot_inspector import (
    SweetSpotInspector,
    extract_roi_from_frame,
    heuristic_roi_anomaly,
)

ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / "weights"

# Đường dẫn mặc định tới weights và dữ liệu mẫu fallback
DEFAULT_PATHS = {
    "bottom_yolo": WEIGHTS_DIR / "bottle_bottom_yolov8n_seg.pt",
    "bottom_patchcore": WEIGHTS_DIR / "bottle_bottom_patchcore.pt",
    "water_yolo": WEIGHTS_DIR / "water_surface_yolov8n_seg.pt",
    "water_patchcore": WEIGHTS_DIR / "water_surface_patchcore.pt",
    "external_yolo": ROOT / "data" / "external" / "industrial_plastic_bottle" / "benchmarks" / "weights" / "best.pt",
}

CAMERAS: Dict[str, Dict[str, Any]] = {
    "cam1": {
        "title": "Camera 1 — Đáy chai (Top-down)",
        "subtitle": "Góc thẳng đứng từ trên xuống • Băng chuyền Sweet-Spot Top-3 hoặc Ảnh chụp",
        "mode": "hybrid",
        "view_type": "bottom",
        "portrait": True,
        "sample_dir": ROOT / "data" / "bottle_bottom_inspection" / "dataset",
        "sample_exts": (".jpg", ".jpeg", ".png", ".mov", ".mp4", ".avi"),
    },
    "cam2": {
        "title": "Camera 2 — Mặt nước (Angled 25°)",
        "subtitle": "Góc nghiêng 25° vào miệng chai • Băng chuyền Sweet-Spot Top-5 hoặc Ảnh chụp",
        "mode": "hybrid",
        "view_type": "water_surface",
        "portrait": True,
        "sample_dir": ROOT / "data" / "conveyor_belt_inspection" / "angled_view",
        "sample_exts": (".jpg", ".jpeg", ".png", ".mov", ".mp4", ".avi"),
    },
    "cam3": {
        "title": "Camera 3 — Thân chai Trái (Side-Left)",
        "subtitle": "Góc xiên ngang trái • Tỷ lệ 16:9 • Clip ngắn 2s",
        "mode": "video",
        "portrait": False,
        "sample_dir": ROOT / "data" / "conveyor_belt_inspection" / "horizontal_view",
        "sample_exts": (".mov", ".mp4", ".avi"),
    },
    "cam4": {
        "title": "Camera 4 — Thân chai Phải (Side-Right)",
        "subtitle": "Góc xiên ngang phải (đối xứng Cam 3) • Tỷ lệ 16:9 • Clip ngắn 2s",
        "mode": "video",
        "portrait": False,
        "sample_dir": ROOT / "data" / "conveyor_belt_inspection" / "horizontal_view",
        "sample_exts": (".mov", ".mp4", ".avi"),
    },
}


# ---------------------------------------------------------------------------
# PatchCore Inference (tương thích checkpoint từ notebook & infer_bottle_bottom_video.py)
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


@st.cache_resource(show_spinner="Đang nạp mô hình lên GPU...")
def load_models() -> Dict[str, Any]:
    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    loaded: Dict[str, Any] = {"device": device, "notes": []}

    if YOLO is not None:
        if DEFAULT_PATHS["bottom_yolo"].exists():
            m = YOLO(str(DEFAULT_PATHS["bottom_yolo"]))
            # Warm-up 1 frame giả để CUDA khởi tạo trước
            m.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640, device=device, verbose=False)
            loaded["bottom_yolo"] = m
        else:
            loaded["notes"].append(f"Thiếu {DEFAULT_PATHS['bottom_yolo'].name}")

        if DEFAULT_PATHS["water_yolo"].exists():
            m = YOLO(str(DEFAULT_PATHS["water_yolo"]))
            m.predict(np.zeros((640, 640, 3), dtype=np.uint8), imgsz=640, device=device, verbose=False)
            loaded["water_yolo"] = m
        elif DEFAULT_PATHS["external_yolo"].exists():
            m = YOLO(str(DEFAULT_PATHS["external_yolo"]))
            loaded["water_yolo"] = m
            loaded["notes"].append("Cam 2 dùng tạm weights/best.pt (chưa có water_surface_yolov8n_seg.pt)")

    if torch is not None:
        if DEFAULT_PATHS["bottom_patchcore"].exists():
            loaded["bottom_patchcore"] = PatchCoreAdapter(DEFAULT_PATHS["bottom_patchcore"], device)
        else:
            loaded["notes"].append("Cam 1 chưa có bottle_bottom_patchcore.pt → dùng bộ chấm điểm ROI cục bộ")

        if DEFAULT_PATHS["water_patchcore"].exists():
            loaded["water_patchcore"] = PatchCoreAdapter(DEFAULT_PATHS["water_patchcore"], device)
        else:
            loaded["notes"].append("Cam 2 chưa có water_surface_patchcore.pt → dùng bộ chấm điểm ROI cục bộ")

    return loaded


# ---------------------------------------------------------------------------
# Tiện ích Camera (DroidCam USB / IP Webcam) & Xoay khung hình
# ---------------------------------------------------------------------------
def orient_frame(frame_bgr: np.ndarray, want_portrait: bool, rotate_cw: bool) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    is_portrait = h > w
    if want_portrait != is_portrait:
        code = cv2.ROTATE_90_CLOCKWISE if rotate_cw else cv2.ROTATE_90_COUNTERCLOCKWISE
        return cv2.rotate(frame_bgr, code)
    return frame_bgr


def normalize_droidcam_url(raw: str) -> str:
    s = raw.strip()
    if s.startswith("http://") or s.startswith("https://") or s.startswith("rtsp://"):
        return s
    if ":" in s:
        return f"http://{s}/video"
    return f"http://{s}:4747/video"


class LiveCameraManager:
    """Giữ kết nối camera liên tục trên luồng nền để luôn xem live và chụp tức thời."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq = 0
        self._source_label: str = ""
        self._last_error: str = ""

    def is_connected(self) -> bool:
        with self._lock:
            return self._running and self._cap is not None and self._cap.isOpened()

    @property
    def source_label(self) -> str:
        return self._source_label

    @property
    def last_error(self) -> str:
        return self._last_error

    def connect(self, source: Any, width: int = 1280, height: int = 720) -> bool:
        self.disconnect()
        backend = cv2.CAP_DSHOW if isinstance(source, int) else cv2.CAP_FFMPEG
        cap = cv2.VideoCapture(source, backend)
        if not cap.isOpened():
            cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            self._last_error = f"Không mở được camera: {source}"
            return False
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        with self._lock:
            self._source_raw = source
            self._cap = cap
            self._running = True
            self._latest_frame = None
            self._frame_seq = 0
            self._source_label = str(source)
            self._last_error = ""
            self._want_portrait = False
            self._rotate_cw = True

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()
        return True

    def set_preview_orientation(self, want_portrait: bool, rotate_cw: bool) -> None:
        self._want_portrait = want_portrait
        self._rotate_cw = rotate_cw

    def _reader_loop(self) -> None:
        fail_count = 0
        while True:
            with self._lock:
                if not self._running or self._cap is None:
                    break
                cap = self._cap
            ok, frame = cap.read()
            if ok and frame is not None:
                fail_count = 0
                with self._lock:
                    self._latest_frame = frame
                    self._frame_seq += 1
            else:
                fail_count += 1
                time.sleep(0.03)
                # Tự động reconnect nếu luồng DroidCam IP tạm rớt quá ~1.5s
                if fail_count >= 50:
                    fail_count = 0
                    with self._lock:
                        if not self._running:
                            break
                        src = getattr(self, "_source_raw", None)
                        old_cap = self._cap
                    if old_cap is not None:
                        old_cap.release()
                    if src is not None:
                        backend = cv2.CAP_DSHOW if isinstance(src, int) else cv2.CAP_FFMPEG
                        new_cap = cv2.VideoCapture(src, backend)
                        if new_cap.isOpened():
                            new_cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                            with self._lock:
                                self._cap = new_cap

    def get_preview_jpeg(self) -> Optional[bytes]:
        frame = self.get_latest_frame(
            getattr(self, "_want_portrait", False),
            getattr(self, "_rotate_cw", True),
        )
        if frame is None:
            return None
        h, w = frame.shape[:2]
        max_w = 540
        if w > max_w:
            frame = cv2.resize(frame, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    def disconnect(self) -> None:
        with self._lock:
            self._running = False
            cap = self._cap
            self._cap = None
            self._latest_frame = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if cap is not None:
            cap.release()

    def get_latest_frame(self, want_portrait: bool, rotate_cw: bool) -> Optional[np.ndarray]:
        with self._lock:
            frame = None if self._latest_frame is None else self._latest_frame.copy()
        if frame is None:
            return None
        return orient_frame(frame, want_portrait, rotate_cw)

    def record_clip(
        self,
        duration_sec: float,
        stride: int,
        want_portrait: bool,
        rotate_cw: bool,
    ) -> List[np.ndarray]:
        frames: List[np.ndarray] = []
        t0 = time.perf_counter()
        last_seq = -1
        step = 0
        while (time.perf_counter() - t0) < duration_sec:
            with self._lock:
                seq = self._frame_seq
                frame = None if self._latest_frame is None else self._latest_frame.copy()
                running = self._running
            if not running:
                break
            if frame is not None and seq != last_seq:
                last_seq = seq
                if step % max(1, stride) == 0:
                    frames.append(orient_frame(frame, want_portrait, rotate_cw))
                step += 1
            else:
                time.sleep(0.01)
        return frames


@st.cache_resource
def get_camera_manager() -> LiveCameraManager:
    return LiveCameraManager()


@st.cache_resource
def start_mjpeg_server(_cam_mgr: LiveCameraManager) -> int:
    """Chạy MJPEG HTTP server nội bộ để stream live 25fps không nhấp nháy trên Streamlit."""

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if not self.path.startswith("/stream.mjpg"):
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
            self.end_headers()
            try:
                while _cam_mgr.is_connected():
                    jpg = _cam_mgr.get_preview_jpeg()
                    if jpg is None:
                        time.sleep(0.03)
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                    time.sleep(0.04)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = int(server.server_address[1])
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return port


def load_video_frames(video_path: Path, stride: int = 3, max_frames: int = 120) -> List[np.ndarray]:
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
                frames.append(frame)
            idx += 1
    finally:
        cap.release()
    return frames


VIDEO_EXTS = {".mov", ".mp4", ".avi", ".mkv"}


@st.cache_data(show_spinner=False)
def list_samples(sample_dir_str: str, exts: Tuple[str, ...]) -> List[str]:
    sample_dir = Path(sample_dir_str)
    if not sample_dir.exists():
        return []
    files = [str(p) for p in sample_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    return sorted(files)[:30]


# ---------------------------------------------------------------------------
# Hàm Suy Luận cho từng Góc Camera
# ---------------------------------------------------------------------------
def infer_image_view(
    frame_bgr: np.ndarray,
    yolo_model: Any,
    patchcore_model: Optional[PatchCoreAdapter],
    device: str,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    h, w = frame_bgr.shape[:2]
    vis = cv2.resize(frame_bgr, (640, int(640 * h / max(w, 1))))
    sx, sy = vis.shape[1] / max(w, 1), vis.shape[0] / max(h, 1)

    roi = extract_roi_from_frame(frame_bgr, yolo_model, device=device, conf_thresh=0.30)
    crop_rgb = roi["crop_rgb"]
    crop_mask = roi["crop_mask"]
    mask_u8 = roi["mask_u8"]
    bbox = roi["bbox"]
    seg_conf = roi["seg_conf"]

    if mask_u8 is not None:
        contours, _ = cv2.findContours(
            cv2.resize(mask_u8, (vis.shape[1], vis.shape[0])), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(vis, contours, -1, (255, 220, 0), 2)

    if patchcore_model is not None:
        score, heatmap = patchcore_model.predict(crop_rgb, crop_mask=crop_mask)
        threshold = patchcore_model.threshold
        is_abnormal = score >= threshold
        engine_label = "YOLOv8-seg + Mask-Aware PatchCore"
    else:
        score, heatmap = heuristic_roi_anomaly(crop_rgb)
        threshold = 0.55
        is_abnormal = score >= threshold
        engine_label = "YOLOv8-seg + ROI Fallback"

    color = (0, 0, 255) if is_abnormal else (0, 200, 0)
    x1, y1, x2, y2 = bbox
    cv2.rectangle(vis, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), color, 2)

    # Tạo ảnh heatmap overlay bên cạnh
    heat_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat_color = cv2.applyColorMap(cv2.resize(heat_norm, (256, 256)), cv2.COLORMAP_JET)
    crop_bgr = cv2.resize(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR), (256, 256))
    heat_overlay = cv2.addWeighted(crop_bgr, 0.58, heat_color, 0.42, 0)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "DEFECTIVE" if is_abnormal else "PASSED",
        "is_abnormal": is_abnormal,
        "score": round(score, 3),
        "threshold": round(threshold, 3),
        "seg_conf": round(seg_conf, 2),
        "latency_ms": round(latency_ms, 1),
        "engine": engine_label,
        "vis_rgb": cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
        "heat_rgb": cv2.cvtColor(heat_overlay, cv2.COLOR_BGR2RGB),
    }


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


def infer_video_view(frames_bgr: List[np.ndarray]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if len(frames_bgr) < 2:
        return {
            "status": "ERROR",
            "is_abnormal": False,
            "score": 0.0,
            "threshold": 0.60,
            "latency_ms": 0.0,
            "engine": "KinematicOpticalFlow",
            "vis_rgb": None,
            "heat_rgb": None,
            "detail": "Không đủ khung hình (< 2 frame).",
        }

    # Resize chuẩn tốc độ cao trước khi chạy Farneback Optical Flow trên CPU
    resized = [cv2.resize(f, (480, 270), interpolation=cv2.INTER_AREA) for f in frames_bgr]
    detector = KinematicOpticalFlowDetector(min_track_length=3)
    res = detector.process_video_frames(resized)

    is_abnormal = res["prediction"] == "ABNORMAL"
    vis = resized[len(resized) // 2].copy()
    cand = res["candidate"]
    if cand["w"] > 0 and cand["h"] > 0:
        color = (0, 0, 255) if is_abnormal else (0, 180, 255)
        cv2.rectangle(vis, (cand["x"], cand["y"]), (cand["x"] + cand["w"], cand["y"] + cand["h"]), color, 2)

    # Tạo bản đồ quang lưu từ cặp frame giữa clip
    mid = len(resized) // 2
    g_prev = detector.preprocess_frame(resized[max(0, mid - 1)])
    g_curr = detector.preprocess_frame(resized[mid])
    _, _, flow_mag, _ = detector.extract_candidates(g_curr, g_prev)
    flow_vis = cv2.normalize(flow_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    flow_color = cv2.applyColorMap(flow_vis, cv2.COLORMAP_INFERNO)

    latency_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "status": "DEFECTIVE" if is_abnormal else "PASSED",
        "is_abnormal": is_abnormal,
        "score": float(res["score"]),
        "threshold": 0.60,
        "latency_ms": round(latency_ms, 1),
        "engine": f"KinematicOpticalFlow ({len(resized)} frames)",
        "vis_rgb": cv2.cvtColor(vis, cv2.COLOR_BGR2RGB),
        "heat_rgb": cv2.cvtColor(flow_color, cv2.COLOR_BGR2RGB),
        "detail": (
            f"Tracks xác nhận: {res['confirmed_tracks_count']} | "
            f"Bọt khí đã lọc: {res['rejected_bubbles_count']} | "
            f"Lóa sáng đã lọc: {res['rejected_glares_count']}"
        ),
    }


# ---------------------------------------------------------------------------
# Giao diện Streamlit (Single-Page 2x2 Dashboard)
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Demo Kiểm Định Chai Nước 4 Góc", layout="wide")
    st.title("Demo Kiểm Định Dị Vật Chai Nước — 4 Góc Camera")

    if "results" not in st.session_state:
        st.session_state["results"] = {}

    models_bundle = load_models()
    cam_mgr = get_camera_manager()

    with st.sidebar:
        st.header("Cấu hình")
        st.caption(f"Thiết bị: **{models_bundle['device'].upper()}**")
        if models_bundle["notes"]:
            for note in models_bundle["notes"]:
                st.caption(f"- {note}")

        source_mode = st.radio(
            "Nguồn hình ảnh",
            ["DroidCam IP", "DroidCam USB", "Dữ liệu mẫu (Fallback)"],
        )
        if source_mode == "DroidCam IP":
            raw_ip = st.text_input("IP / URL DroidCam", value="192.168.15.103")
            cam_source: Any = normalize_droidcam_url(raw_ip)
        elif source_mode == "DroidCam USB":
            cam_source = int(st.number_input("Camera Index", min_value=0, max_value=10, value=1, step=1))
        else:
            cam_source = None

        if source_mode != "Dữ liệu mẫu (Fallback)":
            c_conn1, c_conn2 = st.columns(2)
            with c_conn1:
                if st.button("Kết nối", type="primary", use_container_width=True):
                    if not cam_mgr.connect(cam_source):
                        st.error(cam_mgr.last_error)
            with c_conn2:
                if st.button("Ngắt kết nối", use_container_width=True):
                    cam_mgr.disconnect()

            if cam_mgr.is_connected():
                st.success(f"Đang mở: {cam_mgr.source_label}")
            else:
                st.info("Chưa kết nối camera")

        with st.expander("Tùy chọn nâng cao", expanded=False):
            hybrid_mode = st.radio(
                "Chế độ Cam 1 & 2 (Live)",
                ["Video băng chuyền (Sweet-Spot Top-K)", "Ảnh tĩnh đơn lẻ"],
            )
            sweet_spot_x = st.slider("Vùng ngọt X (tỉ lệ)", 0.10, 0.90, (0.25, 0.75), 0.05)
            sweet_spot_y = st.slider("Vùng ngọt Y (tỉ lệ)", 0.10, 0.90, (0.20, 0.80), 0.05)
            top_k_bottom = st.slider("Top-K Đáy chai (Cam 1)", 1, 7, 3, 1)
            top_k_water = st.slider("Top-K Mặt nước (Cam 2)", 1, 9, 5, 1)
            rotate_cw = st.checkbox("Xoay 90° theo chiều kim đồng hồ", value=True)
            clip_duration = st.slider("Thời lượng quay video (giây)", 1.0, 6.0, 2.5, 0.2)
            clip_stride = st.slider("Stride lấy mẫu frame", 1, 6, 2, 1)

        if st.button("Xóa kết quả 4 góc", use_container_width=True):
            st.session_state["results"] = {}
            st.rerun()

    # Khu vực điều khiển chụp/quay tuần tự từng góc
    st.subheader("1. Thu nhận & Phân tích")
    col_ctrl, col_preview = st.columns([1.1, 1.2])

    with col_ctrl:
        selected_cam = st.selectbox(
            "Góc camera hiện tại",
            options=list(CAMERAS.keys()),
            format_func=lambda k: CAMERAS[k]["title"],
        )
        cam_cfg = CAMERAS[selected_cam]
        st.caption(cam_cfg["subtitle"])

        if source_mode == "Dữ liệu mẫu (Fallback)":
            samples = list_samples(str(cam_cfg["sample_dir"]), cam_cfg["sample_exts"])
            chosen_sample = st.selectbox("Chọn file mẫu trong data/", samples if samples else ["Không tìm thấy file mẫu"])
            uploaded = st.file_uploader("Hoặc tải file từ máy (Ảnh hoặc Video 1 chai)", type=["jpg", "jpeg", "png", "mov", "mp4", "avi"])

            if st.button("Chạy phân tích mẫu", type="primary", use_container_width=True):
                if uploaded is not None:
                    ext = Path(uploaded.name).suffix.lower()
                else:
                    ext = Path(chosen_sample).suffix.lower()
                is_video_input = ext in VIDEO_EXTS

                if cam_cfg["mode"] == "hybrid":
                    yolo_m = models_bundle.get("bottom_yolo" if selected_cam == "cam1" else "water_yolo")
                    pc_m = models_bundle.get("bottom_patchcore" if selected_cam == "cam1" else "water_patchcore")
                    top_k_val = top_k_bottom if selected_cam == "cam1" else top_k_water

                    if is_video_input:
                        if uploaded is not None:
                            tmp_path = ROOT / f"_tmp_demo_upload{ext}"
                            tmp_path.write_bytes(uploaded.read())
                            frames = load_video_frames(tmp_path, stride=clip_stride, max_frames=120)
                        else:
                            frames = load_video_frames(Path(chosen_sample), stride=clip_stride, max_frames=120)
                        with st.spinner("Đang quét Sweet-Spot & chấm điểm Top-K..."):
                            st.session_state["results"][selected_cam] = infer_sweet_spot_video_view(
                                frames_bgr=frames,
                                yolo_model=yolo_m,
                                patchcore_model=pc_m,
                                device=models_bundle["device"],
                                view_type=cam_cfg["view_type"],
                                sweet_spot_x=sweet_spot_x,
                                sweet_spot_y=sweet_spot_y,
                                top_k=top_k_val,
                            )
                    else:
                        if uploaded is not None:
                            file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
                            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                        else:
                            frame = cv2.imread(chosen_sample)
                        if frame is not None:
                            st.session_state["results"][selected_cam] = infer_image_view(
                                frame, yolo_m, pc_m, models_bundle["device"]
                            )
                else:
                    if uploaded is not None:
                        tmp_path = ROOT / f"_tmp_demo_upload{ext}"
                        tmp_path.write_bytes(uploaded.read())
                        frames = load_video_frames(tmp_path, stride=clip_stride, max_frames=60)
                    else:
                        frames = load_video_frames(Path(chosen_sample), stride=clip_stride, max_frames=60)
                    st.session_state["results"][selected_cam] = infer_video_view(frames)
        else:
            use_single_image = cam_cfg["mode"] == "hybrid" and hybrid_mode == "Ảnh tĩnh đơn lẻ"
            if use_single_image:
                btn_label = "Chụp & Dự đoán"
            elif cam_cfg["mode"] == "hybrid":
                btn_label = f"Quay {clip_duration:.1f}s & Kiểm định Sweet-Spot"
            else:
                btn_label = f"Quay {clip_duration:.1f}s & Dự đoán"

            if st.button(btn_label, type="primary", use_container_width=True):
                if not cam_mgr.is_connected():
                    st.error("Camera chưa kết nối. Hãy bấm 'Kết nối' ở thanh bên trái.")
                elif use_single_image:
                    frame = cam_mgr.get_latest_frame(cam_cfg["portrait"], rotate_cw)
                    if frame is None:
                        st.warning("Đang chờ khung hình từ camera, thử bấm lại sau 1 giây.")
                    else:
                        yolo_m = models_bundle.get("bottom_yolo" if selected_cam == "cam1" else "water_yolo")
                        pc_m = models_bundle.get("bottom_patchcore" if selected_cam == "cam1" else "water_patchcore")
                        st.session_state["results"][selected_cam] = infer_image_view(
                            frame, yolo_m, pc_m, models_bundle["device"]
                        )
                elif cam_cfg["mode"] == "hybrid":
                    with st.spinner(f"Đang quay {clip_duration:.1f}s chai qua băng chuyền..."):
                        frames = cam_mgr.record_clip(clip_duration, clip_stride, cam_cfg["portrait"], rotate_cw)
                    if not frames:
                        st.error("Không thu được khung hình từ luồng live.")
                    else:
                        yolo_m = models_bundle.get("bottom_yolo" if selected_cam == "cam1" else "water_yolo")
                        pc_m = models_bundle.get("bottom_patchcore" if selected_cam == "cam1" else "water_patchcore")
                        top_k_val = top_k_bottom if selected_cam == "cam1" else top_k_water
                        with st.spinner("Đang lọc Sweet-Spot & tổng hợp Top-K..."):
                            st.session_state["results"][selected_cam] = infer_sweet_spot_video_view(
                                frames_bgr=frames,
                                yolo_model=yolo_m,
                                patchcore_model=pc_m,
                                device=models_bundle["device"],
                                view_type=cam_cfg["view_type"],
                                sweet_spot_x=sweet_spot_x,
                                sweet_spot_y=sweet_spot_y,
                                top_k=top_k_val,
                            )
                else:
                    with st.spinner(f"Đang ghi {clip_duration:.1f}s từ luồng live..."):
                        frames = cam_mgr.record_clip(clip_duration, clip_stride, cam_cfg["portrait"], rotate_cw)
                    if not frames:
                        st.error("Không thu được khung hình từ luồng live.")
                    else:
                        st.session_state["results"][selected_cam] = infer_video_view(frames)

    with col_preview:
        if source_mode == "Dữ liệu mẫu (Fallback)":
            st.caption("Đang ở chế độ dữ liệu mẫu.")
        elif not cam_mgr.is_connected():
            st.caption("Bấm 'Kết nối' ở thanh bên trái để mở camera liên tục.")
        else:
            cam_mgr.set_preview_orientation(cam_cfg["portrait"], rotate_cw)
            mjpeg_port = start_mjpeg_server(cam_mgr)
            st.markdown(
                f'<img src="http://127.0.0.1:{mjpeg_port}/stream.mjpg?cam={selected_cam}" '
                'style="width:100%; max-height:420px; object-fit:contain; border-radius:6px; background:#111;" />',
                unsafe_allow_html=True,
            )
            st.caption("Live Camera (stream liên tục)")

    # Khu vực 2: Bảng tổng hợp 4 góc (2x2)
    st.divider()
    st.subheader("2. Kết quả 4 Góc & Phán quyết Tổng thể")

    results = st.session_state["results"]
    if len(results) > 0:
        any_defect = any(r.get("is_abnormal") for r in results.values())
        done_count = len(results)
        if any_defect:
            st.error(f"KẾT LUẬN: **DEFECTIVE (PHÁT HIỆN DỊ VẬT)** — Đã kiểm tra {done_count}/4 góc")
        elif done_count == 4:
            st.success("KẾT LUẬN: **PASSED (ĐẠT CHUẨN 4/4 GÓC)**")
        else:
            st.warning(f"Đang kiểm tra ({done_count}/4 góc đã có kết quả, chưa phát hiện lỗi).")

    row1 = st.columns(2)
    row2 = st.columns(2)
    grid_slots = [("cam1", row1[0]), ("cam2", row1[1]), ("cam3", row2[0]), ("cam4", row2[1])]

    for cam_id, slot in grid_slots:
        with slot:
            with st.container(border=True):
                st.markdown(f"**{CAMERAS[cam_id]['title']}**")
                res = results.get(cam_id)
                if res is None:
                    st.caption("Chưa có dữ liệu.")
                else:
                    badge = "**DEFECTIVE**" if res["is_abnormal"] else "**PASSED**"
                    st.markdown(
                        f"{badge} | Score: `{res['score']}` (ngưỡng `{res['threshold']}`) | "
                        f"`{res['latency_ms']} ms`"
                    )
                    st.caption(f"{res['engine']}" + (f" • {res['detail']}" if "detail" in res else ""))
                    c_img1, c_img2 = st.columns(2)
                    if res.get("vis_rgb") is not None:
                        c_img1.image(res["vis_rgb"], caption="ROI / Sweet-Spot", use_container_width=True)
                    if res.get("heat_rgb") is not None:
                        c_img2.image(res["heat_rgb"], caption="Heatmap / Optical Flow", use_container_width=True)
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


if __name__ == "__main__":
    main()
