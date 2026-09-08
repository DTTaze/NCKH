"""
Mô-đun Baseline Phát hiện Dị vật qua Sai khác Thời gian (Temporal Frame Difference).

Pipeline:
1. Frame Difference: diff = abs(frame_t - frame_t_minus_1)
2. Thresholding: diff > T -> binary mask
3. Morphology: Opening (khử nhiễu muối tiêu) + Closing/Dilation (kết nối blob)
4. Connected Components: Trích xuất thành phần liên thông, diện tích, bounding box, tâm
5. Candidate Selection: Lọc ứng viên dị vật theo ngưỡng diện tích & đo đạc năng lượng tín hiệu (Temporal Signal)

Mục tiêu khoa học:
Đánh giá định lượng xem chuyển động của dị vật (foreign object) trong môi trường chất lỏng
có tạo ra xung tín hiệu thời gian (temporal signal) đủ mạnh vượt trội so với nhiễu nền (noise floor) hay không.
"""

from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np


class FrameDifferenceDetector:
    """
    Bộ phát hiện ứng viên dị vật dựa trên sai phân khung hình liền kề (Adjacent Frame Differencing).
    """

    def __init__(
        self,
        threshold: int = 15,
        morph_kernel_size: int = 3,
        morph_open_iter: int = 1,
        morph_close_iter: int = 1,
        min_area: int = 10,
        max_area: int = 8000,
        blur_ksize: int = 3,
    ):
        """
        Khởi tạo pipeline sai phân khung hình.

        Args:
            threshold (int): Ngưỡng cắt nhị phân sai phân cường độ pixel (default: 15)
            morph_kernel_size (int): Kích thước kernel hình thái học (default: 3x3)
            morph_open_iter (int): Số lần lặp phép mở (Opening) để khử nhiễu rời rạc (default: 1)
            morph_close_iter (int): Số lần lặp phép đóng (Closing) để nối liền đốm dị vật (default: 1)
            min_area (int): Diện tích tối thiểu (pixel) để coi là ứng viên dị vật (default: 10)
            max_area (int): Diện tích tối đa (pixel) để loại trừ nhiễu toàn khung (default: 8000)
            blur_ksize (int): Kích thước kernel Gaussian làm mịn nhẹ trước khi trừ (0 để tắt) (default: 3)
        """
        self.threshold = threshold
        self.morph_kernel_size = morph_kernel_size
        self.morph_open_iter = morph_open_iter
        self.morph_close_iter = morph_close_iter
        self.min_area = min_area
        self.max_area = max_area
        self.blur_ksize = blur_ksize

        # Khởi tạo morphological kernel
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.morph_kernel_size, self.morph_kernel_size)
        )

        self.prev_gray: Optional[np.ndarray] = None

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Chuyển khung hình sang ảnh xám (Grayscale) và làm mịn nhẹ (nếu cấu hình).
        """
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        if self.blur_ksize > 1 and self.blur_ksize % 2 == 1:
            gray = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)

        return gray

    def compute_difference(self, gray_curr: np.ndarray, gray_prev: np.ndarray) -> np.ndarray:
        """
        Bước 1: Frame Difference
        diff = abs(frame_t - frame_t_minus_1)
        """
        return cv2.absdiff(gray_curr, gray_prev)

    def apply_threshold(self, diff: np.ndarray) -> np.ndarray:
        """
        Bước 2: Threshold
        Chuyển sai phân thành mặt nạ nhị phân (Binary Mask).
        """
        _, thresh_mask = cv2.threshold(diff, self.threshold, 255, cv2.THRESH_BINARY)
        return thresh_mask

    def apply_morphology(self, thresh_mask: np.ndarray) -> np.ndarray:
        """
        Bước 3: Morphology
        - MORPH_OPEN: Khử các điểm nhiễu cô lập (salt-and-pepper / camera sensor noise).
        - MORPH_CLOSE: Lấp các lỗ rỗng bên trong và kết nối các mảnh vỡ của dị vật.
        """
        cleaned = thresh_mask
        if self.morph_open_iter > 0:
            cleaned = cv2.morphologyEx(
                cleaned, cv2.MORPH_OPEN, self.kernel, iterations=self.morph_open_iter
            )
        if self.morph_close_iter > 0:
            cleaned = cv2.morphologyEx(
                cleaned, cv2.MORPH_CLOSE, self.kernel, iterations=self.morph_close_iter
            )
        return cleaned

    def extract_connected_components(
        self, morph_mask: np.ndarray, diff: np.ndarray
    ) -> Tuple[int, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """
        Bước 4: Connected Components
        Phân tách các đốm liên thông 8 hướng (8-connectivity) và trích xuất đặc trưng hình học & năng lượng.
        """
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            morph_mask, connectivity=8
        )

        raw_components = []
        # Nhãn 0 là background, các nhãn 1..num_labels-1 là foreground
        for label_idx in range(1, num_labels):
            area = int(stats[label_idx, cv2.CC_STAT_AREA])
            x = int(stats[label_idx, cv2.CC_STAT_LEFT])
            y = int(stats[label_idx, cv2.CC_STAT_TOP])
            w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
            h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])
            cx, cy = centroids[label_idx]

            # Trích xuất phân bố cường độ sai phân bên trong vùng liên thông
            component_mask = (labels == label_idx)
            component_diff = diff[component_mask]

            mean_signal = float(np.mean(component_diff)) if len(component_diff) > 0 else 0.0
            max_signal = float(np.max(component_diff)) if len(component_diff) > 0 else 0.0
            energy = float(np.sum(component_diff)) if len(component_diff) > 0 else 0.0

            raw_components.append({
                "label_id": label_idx,
                "bbox": (x, y, w, h),
                "centroid": (float(cx), float(cy)),
                "area": area,
                "mean_signal": mean_signal,
                "max_signal": max_signal,
                "energy": energy,
            })

        return num_labels, labels, stats, centroids, raw_components

    def select_candidates(
        self, components: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Bước 5: Candidate Selection
        Lọc ứng viên thỏa mãn điều kiện kích thước vật lý (min_area <= area <= max_area).
        """
        candidates = [
            c for c in components
            if self.min_area <= c["area"] <= self.max_area
        ]
        # Sắp xếp ứng viên theo năng lượng tín hiệu giảm dần
        candidates.sort(key=lambda item: item["energy"], reverse=True)
        return candidates

    def process_pair(
        self,
        frame_curr: np.ndarray,
        frame_prev: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Xử lý cặp 2 khung hình liên tiếp qua toàn bộ quy trình:
        Frame Diff -> Threshold -> Morphology -> Connected Components -> Candidate.

        Returns:
            Dict chứa đầy đủ ảnh trung gian, danh sách candidate và các chỉ số đo đạc tín hiệu thời gian.
        """
        gray_curr = self.preprocess_frame(frame_curr)
        gray_prev = self.preprocess_frame(frame_prev)

        # 1. Frame Difference: diff = abs(frame_t - frame_t_minus_1)
        diff = self.compute_difference(gray_curr, gray_prev)

        # 2. Threshold
        thresh_mask = self.apply_threshold(diff)

        # 3. Morphology
        morph_mask = self.apply_morphology(thresh_mask)

        # 4. Connected Components
        num_labels, labels, stats, centroids, components = self.extract_connected_components(
            morph_mask, diff
        )

        # 5. Candidate
        candidates = self.select_candidates(components)

        # Đo lường thống kê tín hiệu thời gian (Temporal Signal Diagnostics)
        noise_floor = float(np.mean(diff))
        noise_std = float(np.std(diff))
        max_diff = float(np.max(diff))

        if candidates:
            strongest_candidate = candidates[0]
            peak_candidate_signal = strongest_candidate["max_signal"]
            mean_candidate_signal = strongest_candidate["mean_signal"]
            candidate_area = strongest_candidate["area"]
            snr = (peak_candidate_signal - noise_floor) / max(noise_std, 1e-4)
        else:
            peak_candidate_signal = 0.0
            mean_candidate_signal = 0.0
            candidate_area = 0
            snr = 0.0

        return {
            "diff": diff,
            "thresh_mask": thresh_mask,
            "morph_mask": morph_mask,
            "labels": labels,
            "components": components,
            "candidates": candidates,
            "metrics": {
                "noise_floor": noise_floor,
                "noise_std": noise_std,
                "max_diff": max_diff,
                "candidate_count": len(candidates),
                "peak_candidate_signal": peak_candidate_signal,
                "mean_candidate_signal": mean_candidate_signal,
                "candidate_area": candidate_area,
                "snr": max(0.0, snr),
            },
        }

    def process_frame(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """
        Phương thức stream hỗ trợ lặp qua từng frame của video.
        Khung hình đầu tiên lưu lại làm mốc tham chiếu và trả về None.
        """
        gray_curr = self.preprocess_frame(frame)
        if self.prev_gray is None:
            self.prev_gray = gray_curr
            return None

        result = self.process_pair(frame, self.prev_gray)
        self.prev_gray = gray_curr
        return result

    def reset(self):
        """Khởi tạo lại trạng thái của detector."""
        self.prev_gray = None


class OpticalFlowMotionAnomalyDetector:
    """Create a motion anomaly map from optical-flow residuals.

    Pipeline: optical flow -> magnitude ``F_t`` ->
    ``R_t = |F_t - F_normal|`` -> motion anomaly map.
    """

    def __init__(
        self,
        pyr_scale: float = 0.5,
        levels: int = 3,
        winsize: int = 15,
        iterations: int = 3,
        poly_n: int = 5,
        poly_sigma: float = 1.2,
        flags: int = 0,
        anomaly_threshold: float = 1.0,
        blur_ksize: int = 3,
    ):
        self.flow_params = {
            "pyr_scale": pyr_scale, "levels": levels, "winsize": winsize,
            "iterations": iterations, "poly_n": poly_n,
            "poly_sigma": poly_sigma, "flags": flags,
        }
        self.anomaly_threshold = anomaly_threshold
        self.blur_ksize = blur_ksize
        self.normal_flow_magnitude: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame.copy()
        if self.blur_ksize > 1 and self.blur_ksize % 2 == 1:
            gray = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        return gray

    def compute_flow_magnitude(self, frame_curr: np.ndarray, frame_prev: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return dense flow ``(dx, dy)`` and its magnitude map ``F_t``."""
        curr_gray = self.preprocess_frame(frame_curr)
        prev_gray = self.preprocess_frame(frame_prev)
        if curr_gray.shape != prev_gray.shape:
            raise ValueError("frame_curr and frame_prev must have the same spatial shape")
        flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, **self.flow_params)
        return flow, cv2.magnitude(flow[..., 0], flow[..., 1]).astype(np.float32)

    def fit_normal_flow(self, normal_frame_pairs: List[Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """Learn ``F_normal`` as the pixel-wise median magnitude from normal video."""
        if not normal_frame_pairs:
            raise ValueError("normal_frame_pairs must contain at least one frame pair")
        magnitudes = [self.compute_flow_magnitude(curr, prev)[1] for curr, prev in normal_frame_pairs]
        if any(item.shape != magnitudes[0].shape for item in magnitudes):
            raise ValueError("all normal frame pairs must have the same spatial shape")
        self.normal_flow_magnitude = np.median(np.stack(magnitudes), axis=0).astype(np.float32)
        return self.normal_flow_magnitude.copy()

    def set_normal_flow_magnitude(self, normal_flow_magnitude: np.ndarray) -> None:
        """Set an externally computed, per-pixel ``F_normal`` template."""
        if normal_flow_magnitude.ndim != 2:
            raise ValueError("normal_flow_magnitude must be a 2-D magnitude map")
        self.normal_flow_magnitude = normal_flow_magnitude.astype(np.float32, copy=True)

    def process_pair(self, frame_curr: np.ndarray, frame_prev: np.ndarray, normal_flow_magnitude: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Compute residual ``R_t = |F_t - F_normal|`` and its anomaly map."""
        flow, flow_magnitude = self.compute_flow_magnitude(frame_curr, frame_prev)
        reference = normal_flow_magnitude if normal_flow_magnitude is not None else self.normal_flow_magnitude
        if reference is None:
            reference = np.zeros_like(flow_magnitude)
        if reference.shape != flow_magnitude.shape:
            raise ValueError("normal_flow_magnitude shape must match the input frame shape")
        reference = reference.astype(np.float32, copy=False)
        motion_residual = np.abs(flow_magnitude - reference)
        motion_anomaly_mask = (motion_residual >= self.anomaly_threshold).astype(np.uint8) * 255
        motion_anomaly_map = cv2.normalize(motion_residual, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        return {
            "flow": flow,
            "flow_magnitude": flow_magnitude,
            "normal_flow_magnitude": reference.copy(),
            "motion_residual": motion_residual,
            "motion_anomaly_map": motion_anomaly_map,
            "motion_anomaly_mask": motion_anomaly_mask,
            "metrics": {
                "mean_flow_magnitude": float(np.mean(flow_magnitude)),
                "mean_motion_residual": float(np.mean(motion_residual)),
                "max_motion_residual": float(np.max(motion_residual)),
                "anomaly_pixel_count": int(np.count_nonzero(motion_anomaly_mask)),
            },
        }

    def process_frame(self, frame: np.ndarray) -> Optional[Dict[str, Any]]:
        """Streaming counterpart of :meth:`process_pair`."""
        gray = self.preprocess_frame(frame)
        if self.prev_gray is None:
            self.prev_gray = gray
            return None
        result = self.process_pair(frame, self.prev_gray)
        self.prev_gray = gray
        return result

    def reset(self) -> None:
        """Clear the streaming state while retaining the normal-flow template."""
        self.prev_gray = None
