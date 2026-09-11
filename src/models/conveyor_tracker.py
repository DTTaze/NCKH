"""
Mô hình Phát hiện, Bám vết và Chuẩn hóa Vùng Thân Chai trên Băng chuyền (Conveyor Bottle Tracker & Stabilizer).

Đặc tính bài toán:
- Chai nước không có nhãn mác (vỏ nhựa trong suốt chứa chất lỏng).
- Chai di chuyển tịnh tiến liên tục trên băng chuyền (thường theo chiều ngang X hoặc dọc Y).
- Cần:
  1. Phát hiện vị trí từng chai nước (Conveyor Bottle Detection).
  2. Bám vết chai theo thời gian, ước tính vận tốc băng chuyền v_belt (Conveyor Bottle Tracking).
  3. Xác định Vùng Kiểm định Tối ưu (Inspection Zone).
  4. Cắt và bù trừ chuyển động (Motion Stabilization / Spatial Registration) đưa vùng thân chai
     về hệ quy chiếu đồng hành (Co-moving Frame) với kích thước chuẩn hóa (mặc định 360x720).
"""

import sys
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np


class BottleInspectionStatus(Enum):
    APPROACHING = "APPROACHING"      # Chai đang tiến vào trường nhìn
    INSPECTING = "INSPECTING"        # Chai đang nằm trong vùng kiểm định trung tâm
    EVALUATING = "EVALUATING"        # Đang phân tích quang lưu & động học
    PASSED = "PASSED"                # Chai sạch đạt tiêu chuẩn (NORMAL)
    DEFECTIVE = "DEFECTIVE"          # Chai có dị vật bị loại bỏ (ABNORMAL)


@dataclass
class TrackedBottle:
    """Đại diện cho 1 chai nước đang di chuyển trên băng chuyền."""
    bottle_id: int
    first_frame_idx: int
    last_frame_idx: int
    bboxes: List[Tuple[int, int, int, int]] = field(default_factory=list)  # (x, y, w, h)
    centroids: List[Tuple[float, float]] = field(default_factory=list)      # (cx, cy)
    velocities_x: List[float] = field(default_factory=list)
    raw_crops: List[np.ndarray] = field(default_factory=list)               # Frame cắt thô
    stabilized_frames: List[np.ndarray] = field(default_factory=list)        # Frame đã căn chỉnh
    inspection_frame_indices: List[int] = field(default_factory=list)

    status: BottleInspectionStatus = BottleInspectionStatus.APPROACHING
    disappeared: int = 0
    inspection_done: bool = False

    # Kết quả kiểm định
    prediction: Optional[str] = None       # "NORMAL" / "ABNORMAL"
    anomaly_score: float = 0.0
    defect_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    detection_details: Dict[str, Any] = field(default_factory=dict)

    @property
    def current_bbox(self) -> Tuple[int, int, int, int]:
        return self.bboxes[-1] if self.bboxes else (0, 0, 0, 0)

    @property
    def current_centroid(self) -> Tuple[float, float]:
        return self.centroids[-1] if self.centroids else (0.0, 0.0)

    @property
    def estimated_vx(self) -> float:
        if len(self.velocities_x) == 0:
            return 0.0
        return float(np.median(self.velocities_x[-5:]))


class ConveyorBottleTracker:
    """
    Hệ thống phát hiện, bám vết và chuẩn hóa ROI thân chai trên băng chuyền.
    """

    def __init__(
        self,
        inspection_zone: Tuple[float, float] = (0.25, 0.75),  # Vùng kiểm định tỉ lệ [x_start, x_end]
        direction: str = "left_to_right",                     # "left_to_right" hoặc "right_to_left"
        target_bottle_size: Tuple[int, int] = (360, 720),     # (target_w, target_h)
        min_aspect_ratio: float = 1.6,                        # Chiều cao h / w >= 1.6 cho chai đứng
        max_aspect_ratio: float = 5.0,                        # Chiều cao h / w <= 5.0
        min_bottle_area: int = 5000,                          # Diện tích tối thiểu của chai (px)
        max_bottle_area: int = 500000,
        max_association_dist: float = 80.0,                   # Khoảng cách tối đa ghép cặp track
        max_disappeared: int = 5,                             # Số frame mất dấu trước khi đóng track
        min_inspection_frames: int = 12,                      # Số frame tối thiểu trong vùng ROI để phân tích
        max_inspection_frames: int = 60,                      # Số frame tối đa thu thập cho 1 chai
    ):
        self.inspection_zone_ratio = inspection_zone
        self.direction = direction
        self.target_bottle_size = target_bottle_size
        self.min_aspect_ratio = min_aspect_ratio
        self.max_aspect_ratio = max_aspect_ratio
        self.min_bottle_area = min_bottle_area
        self.max_bottle_area = max_bottle_area
        self.max_association_dist = max_association_dist
        self.max_disappeared = max_disappeared
        self.min_inspection_frames = min_inspection_frames
        self.max_inspection_frames = max_inspection_frames

        self.next_bottle_id = 1
        self.active_bottles: List[TrackedBottle] = []
        self.completed_bottles: List[TrackedBottle] = []
        self.conveyor_speed_estimate: float = 0.0

        # Background modeling nhẹ hỗ trợ tách chai nếu cần
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=30, detectShadows=False
        )
        self.prev_frame_gray: Optional[np.ndarray] = None

    def reset(self):
        """Đặt lại toàn bộ trạng thái bám vết."""
        self.next_bottle_id = 1
        self.active_bottles = []
        self.completed_bottles = []
        self.conveyor_speed_estimate = 0.0
        self.prev_frame_gray = None

    def get_inspection_zone_pixels(self, frame_width: int) -> Tuple[int, int]:
        """Tính tọa độ X tuyệt đối của vùng kiểm định trung tâm [x_min, x_max]."""
        x_start = int(frame_width * self.inspection_zone_ratio[0])
        x_end = int(frame_width * self.inspection_zone_ratio[1])
        return x_start, x_end

    def detect_bottles_on_conveyor(
        self,
        frame: np.ndarray,
        reference_bg: Optional[np.ndarray] = None
    ) -> List[Tuple[int, int, int, int]]:
        """
        Phát hiện các ứng viên chai nước trên băng chuyền.
        Đặc thù: Chai nước KHÔNG có nhãn mác (vỏ nhựa trong suốt chứa chất lỏng).
        Phương pháp đa tầng:
        1. Vertical Gradient Column Projection: Phân tích phân bố năng lượng biên dọc Sobel-X
           theo từng cột (chiều rộng chai w_bottle tạo 2 gờ biên đứng rất rõ).
        2. Temporal Frame Difference: Nếu có khung hình trước, kết hợp sai phân thời gian
           để bắt trọn silhouette chuyển động của thân chai.
        3. Lọc theo tỷ lệ hình học vỏ chai đứng (aspect ratio h/w và chiều cao).
        """
        h_frame, w_frame = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Loại trừ phần đáy băng tải chuyển động phía dưới cùng (khoảng 15% dưới cùng)
        belt_cutoff = int(h_frame * 0.88)
        roi = blurred[:belt_cutoff, :]

        # 1. Gradient dọc Sobel X (biên hai bên thân chai tạo gradient X lớn nhất)
        sobel_x = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
        abs_sobel_x = np.abs(sobel_x)

        # 2. Sai phân thời gian nếu có frame trước
        if self.prev_frame_gray is not None and self.prev_frame_gray.shape == gray.shape:
            prev_roi = self.prev_frame_gray[:belt_cutoff, :]
            diff = cv2.absdiff(roi, prev_roi)
            # Kết hợp biên độ Sobel và sai phân thời gian
            combined_energy = abs_sobel_x + diff.astype(np.float32) * 1.5
        else:
            combined_energy = abs_sobel_x

        self.prev_frame_gray = blurred.copy()

        # Tính tổng năng lượng theo từng cột X
        col_energy = np.sum(combined_energy, axis=0)
        # Làm mịn tín hiệu cột với bộ lọc 1D
        k_size = max(5, int(w_frame * 0.02))
        kernel_1d = np.ones(k_size) / float(k_size)
        col_smooth = np.convolve(col_energy, kernel_1d, mode="same")

        baseline = float(np.median(col_smooth))
        threshold = baseline + 0.35 * float(np.std(col_smooth) + 1e-3)
        peak_cols = np.where(col_smooth > threshold)[0]

        candidate_boxes: List[Tuple[int, int, int, int]] = []

        if len(peak_cols) > 0:
            # Gom các cột liền kề thành các dải thân chai (bridge gap giữa 2 vách chai trong suốt)
            bridge_gap = max(15, int(w_frame * 0.08))
            min_w = max(15, int(w_frame * 0.03))
            max_w = int(w_frame * 0.35)

            intervals: List[Tuple[int, int]] = []
            c_start = int(peak_cols[0])
            c_end = int(peak_cols[0])

            for p in peak_cols[1:]:
                p_int = int(p)
                if p_int <= c_end + bridge_gap:
                    c_end = p_int
                else:
                    if min_w <= (c_end - c_start) <= max_w:
                        intervals.append((c_start, c_end))
                    c_start = p_int
                    c_end = p_int

            if min_w <= (c_end - c_start) <= max_w:
                intervals.append((c_start, c_end))

            # Xác định tọa độ Y theo chiều cao thân chai
            for x1, x2 in intervals:
                bw = x2 - x1
                col_slice = combined_energy[:, x1:x2]
                row_energy = np.sum(col_slice, axis=1)
                row_thresh = float(np.mean(row_energy) * 0.15)
                y_indices = np.where(row_energy > row_thresh)[0]

                if len(y_indices) > 0:
                    y1 = int(y_indices.min())
                    y2 = int(y_indices.max())
                    bh = y2 - y1

                    aspect_ratio = bh / max(bw, 1)
                    area = bw * bh

                    # Kiểm tra hình thái học chai đứng
                    if self.min_aspect_ratio <= aspect_ratio <= self.max_aspect_ratio:
                        if bh >= h_frame * 0.30 and area >= self.min_bottle_area:
                            candidate_boxes.append((x1, y1, bw, bh))

        # Sắp xếp các chai theo chiều trục X (từ trái qua phải)
        candidate_boxes.sort(key=lambda b: b[0])
        merged_boxes = self._merge_overlapping_boxes(candidate_boxes)
        return merged_boxes

    def _merge_overlapping_boxes(
        self, boxes: List[Tuple[int, int, int, int]], iou_thresh: float = 0.2
    ) -> List[Tuple[int, int, int, int]]:
        """Hợp nhất các bounding box trùng lặp trên cùng 1 thân chai."""
        if not boxes:
            return []

        merged = []
        used = [False] * len(boxes)

        for i in range(len(boxes)):
            if used[i]:
                continue
            x1, y1, w1, h1 = boxes[i]
            rx1, ry1, rx2, ry2 = x1, y1, x1 + w1, y1 + h1

            for j in range(i + 1, len(boxes)):
                if used[j]:
                    continue
                x2, y2, w2, h2 = boxes[j]
                # Kiểm tra chồng lấn ngang (X overlap)
                overlap_x = max(0, min(rx2, x2 + w2) - max(rx1, x2))
                min_w = min(w1, w2)
                if overlap_x / max(min_w, 1) > 0.4:
                    # Gộp box
                    rx1 = min(rx1, x2)
                    ry1 = min(ry1, y2)
                    rx2 = max(rx2, x2 + w2)
                    ry2 = max(ry2, y2 + h2)
                    used[j] = True

            used[i] = True
            merged.append((rx1, ry1, rx2 - rx1, ry2 - ry1))

        return merged

    def update(
        self,
        frame: np.ndarray,
        frame_idx: int,
        detected_boxes: Optional[List[Tuple[int, int, int, int]]] = None
    ) -> List[TrackedBottle]:
        """
        Cập nhật trạng thái bám vết của các chai trên băng chuyền trong frame hiện tại.
        """
        h_frame, w_frame = frame.shape[:2]
        x_zone_start, x_zone_end = self.get_inspection_zone_pixels(w_frame)

        if detected_boxes is None:
            detected_boxes = self.detect_bottles_on_conveyor(frame)

        # Tính centroid cho các phát hiện mới
        detections = []
        for bx, by, bw, bh in detected_boxes:
            cx = float(bx + bw / 2.0)
            cy = float(by + bh / 2.0)
            detections.append(((bx, by, bw, bh), (cx, cy)))

        # Ghép cặp với active bottles
        matched_bottles = set()
        matched_detections = set()

        if self.active_bottles and detections:
            # Dự đoán vị trí centroid dựa trên vận tốc v_x đã ước tính
            cost_matrix = np.zeros((len(self.active_bottles), len(detections)), dtype=np.float32)
            for i, b in enumerate(self.active_bottles):
                last_cx, last_cy = b.current_centroid
                pred_cx = last_cx + b.estimated_vx
                for j, (bbox, (det_cx, det_cy)) in enumerate(detections):
                    # Trọng số ưu tiên sai khác trục X theo hướng băng chuyền và trục Y ổn định
                    dist = float(np.sqrt((det_cx - pred_cx) ** 2 + ((det_cy - last_cy) * 1.5) ** 2))
                    cost_matrix[i, j] = dist

            # Ghép cặp tham lam
            flat_indices = np.argsort(cost_matrix.ravel())
            for idx in flat_indices:
                i = int(idx // len(detections))
                j = int(idx % len(detections))

                if i in matched_bottles or j in matched_detections:
                    continue

                if cost_matrix[i, j] <= self.max_association_dist:
                    bottle = self.active_bottles[i]
                    bbox, (det_cx, det_cy) = detections[j]

                    # Tính vận tốc tức thời vx
                    last_cx, _ = bottle.current_centroid
                    vx = det_cx - last_cx
                    bottle.velocities_x.append(vx)

                    bottle.bboxes.append(bbox)
                    bottle.centroids.append((det_cx, det_cy))
                    bottle.last_frame_idx = frame_idx
                    bottle.disappeared = 0

                    # Cập nhật vận tốc trung bình toàn hệ thống
                    self.conveyor_speed_estimate = float(
                        0.9 * self.conveyor_speed_estimate + 0.1 * vx
                    )

                    # Quản lý vùng kiểm định (Inspection Zone)
                    in_zone = (x_zone_start <= det_cx <= x_zone_end)
                    if in_zone and not bottle.inspection_done:
                        bottle.status = BottleInspectionStatus.INSPECTING
                        bottle.inspection_frame_indices.append(frame_idx)

                        # Cắt và ổn định khung hình
                        raw_crop, stabilized = self._stabilize_and_crop_bottle(frame, bbox)
                        bottle.raw_crops.append(raw_crop)
                        bottle.stabilized_frames.append(stabilized)

                        if len(bottle.stabilized_frames) >= self.max_inspection_frames:
                            bottle.status = BottleInspectionStatus.EVALUATING
                    elif det_cx > x_zone_end and bottle.status == BottleInspectionStatus.INSPECTING:
                        # Đã rời khỏi vùng kiểm tra -> chuyển sang bước đánh giá
                        bottle.status = BottleInspectionStatus.EVALUATING

                    matched_bottles.add(i)
                    matched_detections.add(j)

        # Xử lý các active bottles không được match
        for i, b in enumerate(self.active_bottles):
            if i not in matched_bottles:
                b.disappeared += 1
                # Nếu đã có đủ frame kiểm tra mà biến mất thì chuyển sang đánh giá
                if b.status == BottleInspectionStatus.INSPECTING and len(b.stabilized_frames) >= self.min_inspection_frames:
                    b.status = BottleInspectionStatus.EVALUATING

        # Tạo mới track cho các phát hiện chưa được ghép cặp
        for j, (bbox, (det_cx, det_cy)) in enumerate(detections):
            if j not in matched_detections:
                # Kiểm tra vị trí vào hợp lý (ở gần mép vào của băng chuyền)
                is_entering = (det_cx < x_zone_start) if self.direction == "left_to_right" else (det_cx > x_zone_end)
                new_bottle = TrackedBottle(
                    bottle_id=self.next_bottle_id,
                    first_frame_idx=frame_idx,
                    last_frame_idx=frame_idx,
                    bboxes=[bbox],
                    centroids=[(det_cx, det_cy)],
                    velocities_x=[self.conveyor_speed_estimate] if self.conveyor_speed_estimate != 0.0 else [],
                    status=BottleInspectionStatus.APPROACHING if is_entering else BottleInspectionStatus.INSPECTING,
                )
                self.next_bottle_id += 1

                # Nếu xuất hiện trực tiếp trong zone
                if x_zone_start <= det_cx <= x_zone_end:
                    raw_crop, stabilized = self._stabilize_and_crop_bottle(frame, bbox)
                    new_bottle.raw_crops.append(raw_crop)
                    new_bottle.stabilized_frames.append(stabilized)
                    new_bottle.inspection_frame_indices.append(frame_idx)

                self.active_bottles.append(new_bottle)

        # Dọn dẹp các chai đã đi ra ngoài màn hình hoặc mất dấu
        survived = []
        for b in self.active_bottles:
            cx, cy = b.current_centroid
            out_of_bounds = (cx > w_frame + 20) if self.direction == "left_to_right" else (cx < -20)
            if b.disappeared > self.max_disappeared or out_of_bounds:
                self.completed_bottles.append(b)
            else:
                survived.append(b)
        self.active_bottles = survived

        return self.active_bottles

    def _stabilize_and_crop_bottle(
        self, frame: np.ndarray, bbox: Tuple[int, int, int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Cắt ROI thân chai nước và căn chỉnh không gian (Spatial Registration & Motion Stabilization).
        Vì chai không có nhãn mác, phần thân chai trong suốt chứa nước là trọng tâm.
        Đưa về kích thước chuẩn hóa target_bottle_size (ví dụ: 360 x 720).
        """
        bx, by, bw, bh = bbox
        frame_h, frame_w = frame.shape[:2]

        # Mở rộng biên an toàn một chút để bao trọn mép ngoài vỏ chai
        pad_x = int(bw * 0.05)
        pad_y = int(bh * 0.02)

        x1 = max(0, bx - pad_x)
        y1 = max(0, by - pad_y)
        x2 = min(frame_w, bx + bw + pad_x)
        y2 = min(frame_h, by + bh + pad_y)

        raw_crop = frame[y1:y2, x1:x2].copy()

        # Resize chuẩn hóa không gian về target size (360x720)
        target_w, target_h = self.target_bottle_size
        stabilized = cv2.resize(raw_crop, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

        return raw_crop, stabilized

    def get_bottles_ready_for_inspection(self) -> List[TrackedBottle]:
        """
        Trả về danh sách các chai nước đã tích lũy đủ khung hình trong Inspection Zone
        và sẵn sàng để đưa vào Kinematic Optical Flow Detector.
        """
        ready = []
        for b in self.active_bottles:
            if not b.inspection_done and b.status == BottleInspectionStatus.EVALUATING:
                if len(b.stabilized_frames) >= self.min_inspection_frames:
                    ready.append(b)
                else:
                    b.inspection_done = True
        return ready
