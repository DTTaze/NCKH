"""
Module Kiểm định Đáy chai & Mặt nước theo Kiến trúc Lai:
Sweet-Spot Virtual Trigger + Quality Gate + Top-K Multi-Frame Fusion.

Thiết kế tối ưu cho bài toán 1 chai di chuyển qua băng chuyền:
1. Tầng 1 (Virtual Trigger): Dùng YOLOv8-seg phát hiện ROI và chỉ thu nhận các
   khung hình khi tâm đối tượng nằm trong Vùng ngọt (Sweet-Spot Zone) ở giữa
   khung hình, không chạm biên.
2. Tầng 2 (Quality Gate & Top-K): Đánh giá độ sắc nét (Laplacian variance),
   độ gần tâm vùng ngọt và độ tin cậy phân đoạn để chọn ra đúng K khung hình
   đẹp nhất (mặc định K=3 cho Đáy chai, K=5 cho Mặt nước).
3. Tầng 3 (PatchCore Multi-Frame Fusion): Chỉ chạy PatchCore trên K khung hình
   đã chọn và tổng hợp phán quyết (Median / Voting cho Đáy chai; Top-2 / Voting
   cho Mặt nước) nhằm loại bỏ nhiễu lóa sáng tức thời và sóng nước.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class CandidateFrame:
    """Thông tin một khung hình ứng viên lọt vào Sweet-Spot Zone."""

    frame_idx: int
    frame_bgr: np.ndarray
    crop_rgb: np.ndarray
    crop_mask: Optional[np.ndarray]
    mask_u8: Optional[np.ndarray]
    bbox: Tuple[int, int, int, int]
    seg_conf: float
    center_xy: Tuple[float, float]
    center_dist: float
    sharpness: float
    in_sweet_spot: bool
    quality_score: float = 0.0
    anomaly_score: float = 0.0
    heatmap: Optional[np.ndarray] = None


def extract_roi_from_frame(
    frame_bgr: np.ndarray,
    yolo_model: Any,
    device: str = "cpu",
    conf_thresh: float = 0.30,
) -> Dict[str, Any]:
    """
    Chạy YOLOv8-seg (hoặc fallback toàn khung) để trích xuất mask, bbox và crop 512x512.
    """
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    crop_rgb = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)
    crop_mask: Optional[np.ndarray] = None
    mask_u8: Optional[np.ndarray] = None
    bbox = (0, 0, w, h)
    seg_conf = 0.0
    has_detection = False

    if yolo_model is not None:
        res = yolo_model.predict(rgb, imgsz=640, conf=conf_thresh, device=device, verbose=False)[0]
        if res.masks is not None and len(res.masks.data) > 0:
            confs = res.boxes.conf.cpu().numpy()
            best = int(np.argmax(confs))
            seg_conf = float(confs[best])
            mask = cv2.resize(res.masks.data[best].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
            mask_u8 = (mask > 0.5).astype(np.uint8) * 255
            k_morph = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, k_morph)
            mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, k_morph)
            x, y, bw, bh = cv2.boundingRect(mask_u8)
            if bw > 0 and bh > 0:
                has_detection = True
                bbox = (x, y, x + bw, y + bh)
                masked_rgb = cv2.bitwise_and(rgb, rgb, mask=mask_u8)
                side = int(max(bw, bh) * 1.03)
                cx, cy = x + bw // 2, y + bh // 2
                x1, y1 = cx - side // 2, cy - side // 2
                x2, y2 = x1 + side, y1 + side
                pl, pt = max(0, -x1), max(0, -y1)
                pr, pb = max(0, x2 - w), max(0, y2 - h)
                if any([pl, pt, pr, pb]):
                    masked_rgb = cv2.copyMakeBorder(
                        masked_rgb, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=(0, 0, 0)
                    )
                    mask_p = cv2.copyMakeBorder(mask_u8, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
                    x1 += pl
                    y1 += pt
                    x2 += pl
                    y2 += pt
                else:
                    mask_p = mask_u8
                crop_rgb = cv2.resize(masked_rgb[y1:y2, x1:x2], (512, 512), interpolation=cv2.INTER_AREA)
                crop_mask = cv2.resize(mask_p[y1:y2, x1:x2], (512, 512), interpolation=cv2.INTER_NEAREST)
        elif res.boxes is not None and len(res.boxes.xyxy) > 0:
            confs = res.boxes.conf.cpu().numpy()
            best = int(np.argmax(confs))
            seg_conf = float(confs[best])
            box = res.boxes.xyxy[best].cpu().numpy().astype(int)
            x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 > x1 and y2 > y1:
                has_detection = True
                bbox = (x1, y1, x2, y2)
                crop_rgb = cv2.resize(rgb[y1:y2, x1:x2], (512, 512), interpolation=cv2.INTER_AREA)

    return {
        "has_detection": has_detection,
        "crop_rgb": crop_rgb,
        "crop_mask": crop_mask,
        "mask_u8": mask_u8,
        "bbox": bbox,
        "seg_conf": seg_conf,
    }


def compute_sharpness(crop_rgb: np.ndarray, crop_mask: Optional[np.ndarray] = None) -> float:
    """Tính độ sắc nét bằng phương sai Laplacian trên vùng ROI."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    if crop_mask is not None:
        valid = crop_mask > 127
        if np.any(valid):
            return float(np.var(lap[valid]))
    return float(np.var(lap))


def heuristic_roi_anomaly(crop_rgb: np.ndarray) -> Tuple[float, np.ndarray]:
    """Bộ chấm điểm dự phòng trên ROI khi chưa có checkpoint PatchCore."""
    gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    diff = cv2.absdiff(gray, blur)
    mask_nonzero = (gray > 10).astype(np.float32)
    diff_masked = diff.astype(np.float32) * mask_nonzero
    heatmap = cv2.GaussianBlur(diff_masked, (0, 0), sigmaX=4, sigmaY=4)
    p99 = float(np.percentile(diff_masked[mask_nonzero > 0], 99.5)) if np.any(mask_nonzero > 0) else 0.0
    score = round(min(0.99, p99 / 45.0), 3)
    return score, heatmap


class SweetSpotInspector:
    """
    Bộ kiểm định 2 tầng (Sweet-Spot Virtual Trigger + Multi-Frame PatchCore Fusion)
    cho 1 chai di chuyển qua băng chuyền ở góc Đáy chai hoặc Mặt nước.
    """

    def __init__(
        self,
        view_type: str = "bottom",
        sweet_spot_x: Tuple[float, float] = (0.25, 0.75),
        sweet_spot_y: Tuple[float, float] = (0.20, 0.80),
        top_k: Optional[int] = None,
        min_votes: Optional[int] = None,
        edge_margin_px: int = 6,
        min_conf: float = 0.30,
        min_area_ratio: float = 0.008,
        max_area_ratio: float = 0.85,
    ) -> None:
        self.view_type = view_type
        self.sweet_spot_x = sweet_spot_x
        self.sweet_spot_y = sweet_spot_y
        if top_k is not None:
            self.top_k = max(1, int(top_k))
        else:
            self.top_k = 3 if view_type == "bottom" else 5

        if min_votes is not None:
            self.min_votes = max(1, int(min_votes))
        else:
            self.min_votes = 2

        self.edge_margin_px = edge_margin_px
        self.min_conf = min_conf
        self.min_area_ratio = min_area_ratio
        self.max_area_ratio = max_area_ratio

    def is_in_sweet_spot(
        self,
        bbox: Tuple[int, int, int, int],
        frame_shape: Tuple[int, int],
    ) -> Tuple[bool, Tuple[float, float], float]:
        """
        Kiểm tra đối tượng có nằm trọn trong Sweet-Spot Zone và không chạm biên không.
        Trả về: (in_zone, (cx, cy), normalized_center_dist).
        """
        h, w = frame_shape[:2]
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        # Kiểm tra chạm biên khung hình
        if (
            x1 <= self.edge_margin_px
            or y1 <= self.edge_margin_px
            or x2 >= (w - self.edge_margin_px)
            or y2 >= (h - self.edge_margin_px)
        ):
            norm_dist = math.hypot((cx - w / 2.0) / max(w / 2.0, 1.0), (cy - h / 2.0) / max(h / 2.0, 1.0))
            return False, (cx, cy), norm_dist

        zx1, zx2 = self.sweet_spot_x[0] * w, self.sweet_spot_x[1] * w
        zy1, zy2 = self.sweet_spot_y[0] * h, self.sweet_spot_y[1] * h
        in_zone = (zx1 <= cx <= zx2) and (zy1 <= cy <= zy2)

        # Khoảng cách chuẩn hóa tới tâm vùng ngọt
        zone_cx = (zx1 + zx2) / 2.0
        zone_cy = (zy1 + zy2) / 2.0
        half_zw = max((zx2 - zx1) / 2.0, 1.0)
        half_zh = max((zy2 - zy1) / 2.0, 1.0)
        norm_dist = math.hypot((cx - zone_cx) / half_zw, (cy - zone_cy) / half_zh)
        return in_zone, (cx, cy), norm_dist

    def _select_top_k(self, candidates: List[CandidateFrame]) -> List[CandidateFrame]:
        if not candidates:
            return []
        max_sharp = max(c.sharpness for c in candidates) + 1e-6
        for c in candidates:
            center_score = max(0.0, 1.0 - min(1.0, c.center_dist))
            sharp_score = c.sharpness / max_sharp
            c.quality_score = 0.45 * center_score + 0.35 * sharp_score + 0.20 * min(1.0, c.seg_conf)
        ranked = sorted(candidates, key=lambda c: c.quality_score, reverse=True)
        chosen = ranked[: self.top_k]
        # Sắp xếp lại theo thứ tự thời gian để hiển thị trực quan
        return sorted(chosen, key=lambda c: c.frame_idx)

    def _aggregate_scores(self, scores: List[float], threshold: float) -> Tuple[float, bool, int]:
        if not scores:
            return 0.0, False, 0
        votes = sum(1 for s in scores if s >= threshold)
        effective_min_votes = min(self.min_votes, len(scores))

        if self.view_type == "bottom":
            # Đáy chai: ưu tiên trung vị (chống nhiễu 1 frame)
            agg_score = float(np.median(scores))
        else:
            # Mặt nước: lấy điểm cao thứ 2 (nếu >= 2 frame) để tránh bỏ sót dị vật trôi
            # nhưng vẫn miễn nhiễm với 1 frame lóa sáng đơn lẻ
            sorted_desc = sorted(scores, reverse=True)
            agg_score = float(sorted_desc[1]) if len(sorted_desc) >= 2 else float(sorted_desc[0])

        is_abnormal = (votes >= effective_min_votes) or (agg_score >= threshold)
        return agg_score, is_abnormal, votes

    def _render_visuals(
        self,
        rep: CandidateFrame,
        is_abnormal: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        frame_bgr = rep.frame_bgr
        h, w = frame_bgr.shape[:2]
        vis = cv2.resize(frame_bgr, (640, int(640 * h / max(w, 1))))
        vh, vw = vis.shape[:2]
        sx, sy = vw / max(w, 1), vh / max(h, 1)

        # Vẽ vùng Sweet-Spot Zone
        zx1 = int(self.sweet_spot_x[0] * vw)
        zx2 = int(self.sweet_spot_x[1] * vw)
        zy1 = int(self.sweet_spot_y[0] * vh)
        zy2 = int(self.sweet_spot_y[1] * vh)
        cv2.rectangle(vis, (zx1, zy1), (zx2, zy2), (0, 220, 255), 2)
        cv2.putText(
            vis,
            "SWEET SPOT",
            (zx1 + 6, max(18, zy1 + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )

        # Vẽ mask YOLO nếu có
        if rep.mask_u8 is not None:
            contours, _ = cv2.findContours(
                cv2.resize(rep.mask_u8, (vw, vh)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(vis, contours, -1, (255, 220, 0), 2)

        # Vẽ bbox kết quả
        color = (0, 0, 255) if is_abnormal else (0, 200, 0)
        x1, y1, x2, y2 = rep.bbox
        cv2.rectangle(vis, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), color, 2)

        # Heatmap overlay
        heatmap = rep.heatmap if rep.heatmap is not None else np.zeros((224, 224), dtype=np.float32)
        heat_norm = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        heat_color = cv2.applyColorMap(cv2.resize(heat_norm, (256, 256)), cv2.COLORMAP_JET)
        crop_bgr = cv2.resize(cv2.cvtColor(rep.crop_rgb, cv2.COLOR_RGB2BGR), (256, 256))
        heat_overlay = cv2.addWeighted(crop_bgr, 0.58, heat_color, 0.42, 0)

        return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), cv2.cvtColor(heat_overlay, cv2.COLOR_BGR2RGB)

    def inspect_frames(
        self,
        frames_bgr: List[np.ndarray],
        yolo_model: Any,
        patchcore_model: Optional[Any],
        device: str = "cpu",
        roi_extractor: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Chạy quy trình kiểm định 2 tầng trên chuỗi frame của 1 chai di chuyển.
        """
        t0 = time.perf_counter()
        if not frames_bgr:
            return {
                "status": "ERROR",
                "is_abnormal": False,
                "score": 0.0,
                "threshold": 0.55,
                "seg_conf": 0.0,
                "latency_ms": 0.0,
                "engine": "SweetSpot + PatchCore",
                "vis_rgb": None,
                "heat_rgb": None,
                "detail": "Không có khung hình nào để xử lý.",
                "selected_cards": [],
            }

        extractor = roi_extractor or extract_roi_from_frame
        in_zone_candidates: List[CandidateFrame] = []
        all_detected_candidates: List[CandidateFrame] = []

        # TẦNG 1: Quét nhẹ bằng YOLO-seg & lọc Sweet-Spot
        for idx, frame_bgr in enumerate(frames_bgr):
            h, w = frame_bgr.shape[:2]
            frame_area = float(max(h * w, 1))
            roi = extractor(frame_bgr, yolo_model, device=device, conf_thresh=self.min_conf)

            # Nếu không có YOLO model, coi toàn khung là 1 candidate tại tâm
            if yolo_model is None and not roi["has_detection"]:
                sharp = compute_sharpness(roi["crop_rgb"], roi["crop_mask"])
                cand = CandidateFrame(
                    frame_idx=idx,
                    frame_bgr=frame_bgr,
                    crop_rgb=roi["crop_rgb"],
                    crop_mask=roi["crop_mask"],
                    mask_u8=roi["mask_u8"],
                    bbox=roi["bbox"],
                    seg_conf=1.0,
                    center_xy=(w / 2.0, h / 2.0),
                    center_dist=0.0,
                    sharpness=sharp,
                    in_sweet_spot=True,
                )
                in_zone_candidates.append(cand)
                all_detected_candidates.append(cand)
                continue

            if not roi["has_detection"] or roi["seg_conf"] < self.min_conf:
                continue

            x1, y1, x2, y2 = roi["bbox"]
            area_ratio = float((x2 - x1) * (y2 - y1)) / frame_area
            if not (self.min_area_ratio <= area_ratio <= self.max_area_ratio):
                continue

            in_zone, center_xy, center_dist = self.is_in_sweet_spot(roi["bbox"], frame_bgr.shape[:2])
            sharp = compute_sharpness(roi["crop_rgb"], roi["crop_mask"])
            cand = CandidateFrame(
                frame_idx=idx,
                frame_bgr=frame_bgr,
                crop_rgb=roi["crop_rgb"],
                crop_mask=roi["crop_mask"],
                mask_u8=roi["mask_u8"],
                bbox=roi["bbox"],
                seg_conf=roi["seg_conf"],
                center_xy=center_xy,
                center_dist=center_dist,
                sharpness=sharp,
                in_sweet_spot=in_zone,
            )
            all_detected_candidates.append(cand)
            if in_zone:
                in_zone_candidates.append(cand)

        # TẦNG 2: Quality Gate & Top-K Selection
        fallback_outside_zone = False
        pool = in_zone_candidates
        if not pool:
            if all_detected_candidates:
                pool = all_detected_candidates
                fallback_outside_zone = True
            else:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                mid_vis = cv2.cvtColor(frames_bgr[len(frames_bgr) // 2], cv2.COLOR_BGR2RGB)
                return {
                    "status": "NO_DETECTION",
                    "is_abnormal": False,
                    "score": 0.0,
                    "threshold": float(patchcore_model.threshold) if patchcore_model is not None else 0.55,
                    "seg_conf": 0.0,
                    "latency_ms": round(latency_ms, 1),
                    "engine": f"SweetSpot (0/{len(frames_bgr)} frames)",
                    "vis_rgb": mid_vis,
                    "heat_rgb": None,
                    "detail": f"Quét {len(frames_bgr)}f nhưng không phát hiện chai trong khung hình.",
                    "selected_cards": [],
                }

        selected = self._select_top_k(pool)

        # TẦNG 3: Chỉ chạy PatchCore trên K frame tốt nhất & Tổng hợp
        scores: List[float] = []
        threshold = float(patchcore_model.threshold) if patchcore_model is not None else 0.55
        engine_name = (
            "SweetSpot YOLOv8-seg + PatchCore"
            if patchcore_model is not None
            else "SweetSpot YOLOv8-seg + ROI Fallback"
        )

        selected_cards: List[Dict[str, Any]] = []
        for cand in selected:
            if patchcore_model is not None:
                sc, hm = patchcore_model.predict(cand.crop_rgb, crop_mask=cand.crop_mask)
            else:
                sc, hm = heuristic_roi_anomaly(cand.crop_rgb)
            cand.anomaly_score = float(sc)
            cand.heatmap = hm
            scores.append(float(sc))

            heat_norm = cv2.normalize(hm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            heat_color = cv2.applyColorMap(cv2.resize(heat_norm, (160, 160)), cv2.COLORMAP_JET)
            crop_bgr = cv2.resize(cv2.cvtColor(cand.crop_rgb, cv2.COLOR_RGB2BGR), (160, 160))
            card_overlay = cv2.cvtColor(cv2.addWeighted(crop_bgr, 0.58, heat_color, 0.42, 0), cv2.COLOR_BGR2RGB)
            selected_cards.append(
                {
                    "frame_idx": cand.frame_idx,
                    "score": round(float(sc), 3),
                    "sharpness": round(cand.sharpness, 1),
                    "seg_conf": round(cand.seg_conf, 2),
                    "overlay_rgb": card_overlay,
                }
            )

        agg_score, is_abnormal, votes = self._aggregate_scores(scores, threshold)

        # Chọn frame đại diện để hiển thị to
        if is_abnormal:
            rep = max(selected, key=lambda c: c.anomaly_score)
        else:
            rep = max(selected, key=lambda c: c.quality_score)

        vis_rgb, heat_rgb = self._render_visuals(rep, is_abnormal)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        zone_note = " (fallback ngoài Sweet-Spot)" if fallback_outside_zone else ""
        agg_rule = "Median" if self.view_type == "bottom" else "Top-2"
        detail = (
            f"Quét {len(frames_bgr)}f → {len(in_zone_candidates)}f trong Sweet-Spot → "
            f"Top-{len(selected)}{zone_note} | Votes: {votes}/{len(selected)} | {agg_rule}: {agg_score:.3f}"
        )

        return {
            "status": "DEFECTIVE" if is_abnormal else "PASSED",
            "is_abnormal": is_abnormal,
            "score": round(agg_score, 3),
            "threshold": round(threshold, 3),
            "seg_conf": round(rep.seg_conf, 2),
            "latency_ms": round(latency_ms, 1),
            "engine": f"{engine_name} (Top-{len(selected)})",
            "vis_rgb": vis_rgb,
            "heat_rgb": heat_rgb,
            "detail": detail,
            "selected_cards": selected_cards,
        }
