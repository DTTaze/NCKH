"""
Mô hình phát hiện dị vật kết hợp Frame Difference, Farneback Optical Flow,
và các bộ lọc đặc trưng động học (Kinematic Filters) & hình thái học (Morphology)
để loại trừ bọt khí (Air Bubbles) và phản xạ lóa sáng (Specular Reflection / Glare).
"""

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np


@dataclass
class CandidateBlob:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid: Tuple[float, float]     # (cx, cy)
    area: float
    circularity: float
    mean_flow_u: float
    mean_flow_v: float
    mean_flow_mag: float
    max_intensity: int
    mean_intensity: float
    tag: str = "CANDIDATE"            # 'CANDIDATE', 'BUBBLE', 'GLARE'


@dataclass
class MotionTrack:
    track_id: int
    centroids: List[Tuple[float, float]] = field(default_factory=list)
    bboxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    areas: List[float] = field(default_factory=list)
    flow_mags: List[float] = field(default_factory=list)
    vy_list: List[float] = field(default_factory=list)
    frames: List[int] = field(default_factory=list)
    disappeared: int = 0
    confirmed: bool = False

    @property
    def length(self) -> int:
        return len(self.centroids)

    @property
    def mean_mag(self) -> float:
        return float(np.mean(self.flow_mags)) if self.flow_mags else 0.0

    @property
    def mean_area(self) -> float:
        return float(np.mean(self.areas)) if self.areas else 0.0

    @property
    def total_displacement(self) -> float:
        if len(self.centroids) < 2:
            return 0.0
        c_start = np.array(self.centroids[0])
        c_end = np.array(self.centroids[-1])
        return float(np.linalg.norm(c_end - c_start))

    @property
    def best_bbox(self) -> Tuple[int, int, int, int]:
        """Lấy bbox ở frame có diện tích / năng lượng lớn nhất."""
        if not self.bboxes:
            return (0, 0, 0, 0)
        best_idx = int(np.argmax(self.areas))
        return self.bboxes[best_idx]


class KinematicOpticalFlowDetector:
    """
    Bộ phát hiện dị vật chai nước dựa trên:
    1. Frame Difference & Farneback Optical Flow
    2. Glare Filter (Lọc vệt lóa sáng bão hòa không nhất quán)
    3. Bubble Filter (Lọc bọt khí tròn di chuyển ngược chiều trọng lực vy < 0)
    4. Centroid Trajectory Tracker (Bám vết chuỗi thời gian)
    """

    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        flow_thresh: float = 0.8,
        diff_thresh: int = 12,
        min_blob_area: int = 15,
        max_blob_area: int = 5000,
        glare_saturation_thresh: int = 245,
        bubble_vy_thresh: float = -0.5,           # Hướng lên trên (v_y < 0)
        bubble_circularity_thresh: float = 0.65,  # Độ tròn > 0.65
        min_track_length: int = 4,                # Số frame tối thiểu để xác nhận dị vật
        max_association_dist: float = 40.0,       # Khoảng cách tối đa để match tracklet
        max_disappeared: int = 4,                 # Số frame cho phép mất dấu trước khi đóng track
        ignore_top_ratio: float = 0.10,           # Bỏ mặt nước / ngấn nước phía trên cổ chai
        ignore_bottom_ratio: float = 0.04,        # Bỏ đáy chai
        ignore_side_ratio: float = 0.05,          # Bỏ mép viền vỏ chai
    ):
        self.flow_params = {
            "pyr_scale": pyr_scale,
            "levels": levels,
            "winsize": winsize,
            "iterations": iterations,
            "poly_n": poly_n,
            "poly_sigma": poly_sigma,
            "flags": 0,
        }
        self.flow_thresh = flow_thresh
        self.diff_thresh = diff_thresh
        self.min_blob_area = min_blob_area
        self.max_blob_area = max_blob_area
        self.glare_saturation_thresh = glare_saturation_thresh
        self.bubble_vy_thresh = bubble_vy_thresh
        self.bubble_circularity_thresh = bubble_circularity_thresh
        self.min_track_length = min_track_length
        self.max_association_dist = max_association_dist
        self.max_disappeared = max_disappeared
        self.ignore_top_ratio = ignore_top_ratio
        self.ignore_bottom_ratio = ignore_bottom_ratio
        self.ignore_side_ratio = ignore_side_ratio

        # Trạng thái theo dõi trong video
        self.next_track_id = 0
        self.active_tracks: List[MotionTrack] = []
        self.archived_tracks: List[MotionTrack] = []
        self.rejected_bubbles_count = 0
        self.rejected_glares_count = 0

    def reset(self):
        """Khởi động lại trạng thái trước khi xử lý video mới."""
        self.next_track_id = 0
        self.active_tracks = []
        self.archived_tracks = []
        self.rejected_bubbles_count = 0
        self.rejected_glares_count = 0

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Chuyển sang ảnh xám và làm mịn nhẹ."""
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()
        return cv2.GaussianBlur(gray, (5, 5), 0)

    def extract_candidates(
        self,
        curr_gray: np.ndarray,
        prev_gray: np.ndarray,
    ) -> Tuple[List[CandidateBlob], np.ndarray, np.ndarray, np.ndarray]:
        """
        Tính Frame Difference, Optical Flow, và lọc các blob bằng luật động học.
        """
        h, w = curr_gray.shape

        # 1. Frame Difference
        frame_diff = cv2.absdiff(curr_gray, prev_gray)

        # 2. Dense Optical Flow (Farneback)
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None, **self.flow_params
        )
        flow_u = flow[..., 0]
        flow_v = flow[..., 1]
        flow_mag = cv2.magnitude(flow_u, flow_v).astype(np.float32)

        # 3. Mặt nạ chuyển động kết hợp
        motion_mask = ((flow_mag > self.flow_thresh) & (frame_diff > self.diff_thresh)).astype(np.uint8) * 255

        # 4. Triệt tiêu vùng biên (mép chai, ngấn nước trên, đáy chai)
        top_y = int(h * self.ignore_top_ratio)
        bot_y = int(h * (1.0 - self.ignore_bottom_ratio))
        side_x = int(w * self.ignore_side_ratio)

        if top_y > 0:
            motion_mask[:top_y, :] = 0
        if bot_y < h:
            motion_mask[bot_y:, :] = 0
        if side_x > 0:
            motion_mask[:, :side_x] = 0
            motion_mask[:, -side_x:] = 0

        # Hình thái học làm sạch nhiễu
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        # 5. Tìm Contours các đối tượng chuyển động
        contours, _ = cv2.findContours(motion_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: List[CandidateBlob] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_blob_area or area > self.max_blob_area:
                continue

            perimeter = cv2.arcLength(cnt, True)
            circularity = float(4.0 * np.pi * area / ((perimeter ** 2) + 1e-5))
            circularity = min(1.0, max(0.0, circularity))

            bx, by, bw, bh = cv2.boundingRect(cnt)
            cx = float(bx + bw / 2.0)
            cy = float(by + bh / 2.0)

            # Lấy giá trị flow và intensity bên trong contour
            blob_roi_mask = np.zeros((bh, bw), dtype=np.uint8)
            shifted_cnt = cnt - np.array([bx, by])
            cv2.drawContours(blob_roi_mask, [shifted_cnt], -1, 255, -1)

            u_roi = flow_u[by : by + bh, bx : bx + bw][blob_roi_mask > 0]
            v_roi = flow_v[by : by + bh, bx : bx + bw][blob_roi_mask > 0]
            mag_roi = flow_mag[by : by + bh, bx : bx + bw][blob_roi_mask > 0]
            gray_roi = curr_gray[by : by + bh, bx : bx + bw][blob_roi_mask > 0]

            if len(mag_roi) == 0:
                continue

            mean_u = float(np.mean(u_roi))
            mean_v = float(np.mean(v_roi))
            mean_mag = float(np.mean(mag_roi))
            max_int = int(np.max(gray_roi)) if len(gray_roi) > 0 else 0
            mean_int = float(np.mean(gray_roi)) if len(gray_roi) > 0 else 0.0

            # --- BỘ LỌC 1: LỌC PHẢN XẠ ÁNH SÁNG (GLARE / SPECULAR REFLECTION) ---
            # Vệt sáng lóa có độ sáng bão hòa (>245), hình dạng dẹt/không tròn,
            # hoặc hướng di chuyển không nhất quán
            if max_int >= self.glare_saturation_thresh and (circularity < 0.25 or mean_mag < 0.9):
                self.rejected_glares_count += 1
                candidates.append(
                    CandidateBlob(
                        bbox=(bx, by, bw, bh),
                        centroid=(cx, cy),
                        area=area,
                        circularity=circularity,
                        mean_flow_u=mean_u,
                        mean_flow_v=mean_v,
                        mean_flow_mag=mean_mag,
                        max_intensity=max_int,
                        mean_intensity=mean_int,
                        tag="GLARE",
                    )
                )
                continue

            # --- BỘ LỌC 2: LỌC BỌT KHÍ (AIR BUBBLE FILTER) ---
            # Bọt khí chuyển động hướng lên trên mặt thoáng (v_y < 0 trong tọa độ ảnh),
            # và có độ tròn cao do sức căng bề mặt (circularity >= 0.65)
            if mean_v < self.bubble_vy_thresh and circularity >= self.bubble_circularity_thresh:
                self.rejected_bubbles_count += 1
                candidates.append(
                    CandidateBlob(
                        bbox=(bx, by, bw, bh),
                        centroid=(cx, cy),
                        area=area,
                        circularity=circularity,
                        mean_flow_u=mean_u,
                        mean_flow_v=mean_v,
                        mean_flow_mag=mean_mag,
                        max_intensity=max_int,
                        mean_intensity=mean_int,
                        tag="BUBBLE",
                    )
                )
                continue

            # --- BỘ LỌC 3: LỌC DẢI SÓNG DAO ĐỘNG NGẤN NƯỚC (MENISCUS SLOSH WAVE) ---
            # Dải sóng dao động ngang ở ngấn nước có tỷ lệ bề ngang rất lớn và dẹt (w/h >= 3.5, w >= 70)
            aspect_ratio = bw / max(bh, 1)
            if aspect_ratio >= 3.5 and bw >= 70:
                continue

            # --- ỨNG VIÊN DỊ VẬT THẬT (FOREIGN OBJECT CANDIDATE) ---
            candidates.append(
                CandidateBlob(
                    bbox=(bx, by, bw, bh),
                    centroid=(cx, cy),
                    area=area,
                    circularity=circularity,
                    mean_flow_u=mean_u,
                    mean_flow_v=mean_v,
                    mean_flow_mag=mean_mag,
                    max_intensity=max_int,
                    mean_intensity=mean_int,
                    tag="CANDIDATE",
                )
            )

        return candidates, frame_diff, flow_mag, motion_mask

    def update_tracks(self, candidates: List[CandidateBlob], frame_idx: int):
        """
        Bám vết Centroid Tracker qua các frame liên tiếp.
        Chỉ theo dõi các blob có tag == 'CANDIDATE'.
        """
        valid_candidates = [c for c in candidates if c.tag == "CANDIDATE"]

        if not self.active_tracks:
            for c in valid_candidates:
                t = MotionTrack(
                    track_id=self.next_track_id,
                    centroids=[c.centroid],
                    bboxes=[c.bbox],
                    areas=[c.area],
                    flow_mags=[c.mean_flow_mag],
                    vy_list=[c.mean_flow_v],
                    frames=[frame_idx],
                )
                self.next_track_id += 1
                self.active_tracks.append(t)
            return

        if not valid_candidates:
            # Tất cả active tracks đều biến mất trong frame này
            for t in self.active_tracks:
                t.disappeared += 1
            self._archive_dead_tracks()
            return

        # Tính ma trận khoảng cách giữa active tracks và valid candidates
        cost_matrix = np.zeros((len(self.active_tracks), len(valid_candidates)), dtype=np.float32)
        for i, t in enumerate(self.active_tracks):
            last_c = np.array(t.centroids[-1])
            for j, c in enumerate(valid_candidates):
                curr_c = np.array(c.centroid)
                cost_matrix[i, j] = np.linalg.norm(curr_c - last_c)

        # Ghép cặp tham lam (Greedy nearest-neighbor)
        matched_tracks = set()
        matched_candidates = set()

        flat_indices = np.argsort(cost_matrix.ravel())
        for idx in flat_indices:
            i = int(idx // len(valid_candidates))
            j = int(idx % len(valid_candidates))

            if i in matched_tracks or j in matched_candidates:
                continue

            if cost_matrix[i, j] <= self.max_association_dist:
                t = self.active_tracks[i]
                c = valid_candidates[j]
                t.centroids.append(c.centroid)
                t.bboxes.append(c.bbox)
                t.areas.append(c.area)
                t.flow_mags.append(c.mean_flow_mag)
                t.vy_list.append(c.mean_flow_v)
                t.frames.append(frame_idx)
                t.disappeared = 0

                # Nếu tồn tại liên tục >= min_track_length, xác nhận track dị vật
                if t.length >= self.min_track_length:
                    t.confirmed = True

                matched_tracks.add(i)
                matched_candidates.add(j)

        # Cập nhật các track không được match
        for i, t in enumerate(self.active_tracks):
            if i not in matched_tracks:
                t.disappeared += 1

        # Tạo track mới cho các candidate chưa match
        for j, c in enumerate(valid_candidates):
            if j not in matched_candidates:
                new_track = MotionTrack(
                    track_id=self.next_track_id,
                    centroids=[c.centroid],
                    bboxes=[c.bbox],
                    areas=[c.area],
                    flow_mags=[c.mean_flow_mag],
                    vy_list=[c.mean_flow_v],
                    frames=[frame_idx],
                )
                self.next_track_id += 1
                self.active_tracks.append(new_track)

        self._archive_dead_tracks()

    def _archive_dead_tracks(self):
        alive_tracks = []
        for t in self.active_tracks:
            if t.disappeared > self.max_disappeared:
                self.archived_tracks.append(t)
            else:
                alive_tracks.append(t)
        self.active_tracks = alive_tracks

    def finalize_video(self) -> Dict[str, Any]:
        """
        Tổng kết toàn bộ video, đưa ra phán quyết NORMAL/ABNORMAL,
        tính toán Anomaly Score và trích xuất Bounding Box ứng viên dị vật.
        """
        all_tracks = self.active_tracks + self.archived_tracks
        confirmed_tracks = [t for t in all_tracks if t.confirmed]

        if confirmed_tracks:
            # Sắp xếp track dị vật theo độ tin cậy: độ dài track * diện tích * vận tốc
            confirmed_tracks.sort(
                key=lambda t: t.length * t.mean_area * (t.mean_mag + 0.1),
                reverse=True,
            )
            best_track = confirmed_tracks[0]
            best_bbox = best_track.best_bbox

            # Tính anomaly score chuẩn hóa [0.60, 0.99]
            # Tỉ lệ thuận với thời gian tồn tại và năng lượng dòng chảy
            confidence_factor = min(1.0, best_track.length / 20.0) * 0.25 + min(1.0, best_track.mean_mag / 3.0) * 0.14
            score = round(min(0.99, 0.60 + confidence_factor), 2)
            prediction = "ABNORMAL"
            candidate_coords = {
                "x": best_bbox[0],
                "y": best_bbox[1],
                "w": best_bbox[2],
                "h": best_bbox[3],
            }
        else:
            # Không có dị vật hợp lệ (chỉ có nền sạch, bọt khí đã bị lọc, hoặc vệt sáng)
            prediction = "NORMAL"
            # Điểm anomaly thấp nếu có nhiễu thoáng qua
            unconfirmed_tracks = [t for t in all_tracks if t.length >= 2]
            max_unconfirmed = max([t.length for t in unconfirmed_tracks], default=0)
            score = round(min(0.40, 0.05 + 0.05 * max_unconfirmed), 2)

            if unconfirmed_tracks:
                unconfirmed_tracks.sort(key=lambda t: t.length * t.mean_area, reverse=True)
                best_bbox = unconfirmed_tracks[0].best_bbox
                candidate_coords = {
                    "x": best_bbox[0],
                    "y": best_bbox[1],
                    "w": best_bbox[2],
                    "h": best_bbox[3],
                }
            else:
                candidate_coords = {"x": 0, "y": 0, "w": 0, "h": 0}

        return {
            "prediction": prediction,
            "score": score,
            "candidate": candidate_coords,
            "total_tracks": len(all_tracks),
            "confirmed_tracks_count": len(confirmed_tracks),
            "rejected_bubbles_count": self.rejected_bubbles_count,
            "rejected_glares_count": self.rejected_glares_count,
        }

    def process_video_frames(
        self,
        frames: List[np.ndarray],
    ) -> Dict[str, Any]:
        """
        Xử lý toàn bộ chuỗi Registered Frames của 1 chai nước.
        """
        self.reset()
        if len(frames) < 2:
            return {
                "prediction": "NORMAL",
                "score": 0.0,
                "candidate": {"x": 0, "y": 0, "w": 0, "h": 0},
                "total_tracks": 0,
                "confirmed_tracks_count": 0,
                "rejected_bubbles_count": 0,
                "rejected_glares_count": 0,
            }

        prev_gray = self.preprocess_frame(frames[0])

        for i in range(1, len(frames)):
            curr_gray = self.preprocess_frame(frames[i])
            candidates, _, _, _ = self.extract_candidates(curr_gray, prev_gray)
            self.update_tracks(candidates, frame_idx=i)
            prev_gray = curr_gray

        return self.finalize_video()
