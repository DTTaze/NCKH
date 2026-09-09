"""
Mô hình phát hiện dị vật bằng Optical Flow và Motion Residual trên Registered Frames.

Pipeline khoa học:
1. Registered frames (data/crop_regions)
       ↓
2. Optical Flow (Farneback dense flow: F_t = (u_t, v_t))
       ↓
3. Flow magnitude (||F_t|| = sqrt(u_t^2 + v_t^2))
       ↓
4. Motion residual (R_t = ||F_t - F_normal||)
       ↓
5. Motion anomaly map & Anomaly Mask
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np


class OpticalFlowAnomalyDetector:
    """
    Bộ phát hiện bất thường chuyển động dựa trên Optical Flow và Motion Residual.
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
        anomaly_threshold: Optional[float] = None,
        blur_ksize: int = 3,
        residual_mode: str = "magnitude",  # 'magnitude' (|Ft - Fnormal|) hoặc 'vector' (||Ft - Fnormal||_2)
        min_contour_area: int = 25,
        ignore_border_ratio: float = 0.05,
        ignore_top_ratio: float = 0.08,  # Bỏ mặt nước / ngấn nước phía trên
        ignore_bottom_ratio: float = 0.03,  # Bỏ đáy chai
    ):
        self.flow_params = {
            "pyr_scale": pyr_scale,
            "levels": levels,
            "winsize": winsize,
            "iterations": iterations,
            "poly_n": poly_n,
            "poly_sigma": poly_sigma,
            "flags": flags,
        }
        self.anomaly_threshold = anomaly_threshold
        self.blur_ksize = blur_ksize
        self.residual_mode = residual_mode
        self.min_contour_area = min_contour_area
        self.ignore_border_ratio = ignore_border_ratio
        self.ignore_top_ratio = ignore_top_ratio
        self.ignore_bottom_ratio = ignore_bottom_ratio

        # Reference template và baseline statistics từ video bình thường
        self.normal_flow: Optional[np.ndarray] = None  # (H, W, 2)
        self.normal_magnitude: Optional[np.ndarray] = None  # (H, W)
        self.normal_stats: Dict[str, float] = {}
        self.prev_gray: Optional[np.ndarray] = None

    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Chuyển ảnh xám và làm mịn nhẹ."""
        if frame.ndim == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        if self.blur_ksize > 1 and self.blur_ksize % 2 == 1:
            gray = cv2.GaussianBlur(gray, (self.blur_ksize, self.blur_ksize), 0)
        return gray

    def compute_optical_flow(
        self, frame_curr: np.ndarray, frame_prev: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Bước 2 & 3: Tính Dense Optical Flow và Flow Magnitude.

        Returns:
            flow: Trường vectơ dòng chảy (H, W, 2) với các thành phần (u, v)
            magnitude: Bản đồ độ lớn ||F_t|| (H, W)
        """
        curr_gray = self.preprocess_frame(frame_curr)
        prev_gray = self.preprocess_frame(frame_prev)

        if curr_gray.shape != prev_gray.shape:
            raise ValueError(
                f"Kích thước 2 khung hình phải trùng khớp: {curr_gray.shape} vs {prev_gray.shape}"
            )

        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray, None, **self.flow_params
        )
        magnitude = cv2.magnitude(flow[..., 0], flow[..., 1]).astype(np.float32)
        return flow, magnitude

    def fit_normal_flow(
        self, normal_frames: List[np.ndarray]
    ) -> Dict[str, Any]:
        """
        Học mô hình dòng chảy chuyển động chuẩn F_normal từ video bình thường (Normal sequence).
        Sử dụng pixel-wise median qua thời gian để khử các dao động tạm thời,
        đồng thời tính thống kê baseline để tự động hiệu chuẩn ngưỡng phát hiện dị vật.

        Returns:
            Dict chứa 'normal_flow', 'normal_magnitude' và 'normal_stats'
        """
        if len(normal_frames) < 2:
            raise ValueError("Cần ít nhất 2 khung hình bình thường để tính F_normal")

        flows = []
        magnitudes = []
        for i in range(1, len(normal_frames)):
            flow, mag = self.compute_optical_flow(normal_frames[i], normal_frames[i - 1])
            flows.append(flow)
            magnitudes.append(mag)

        # Pixel-wise median
        self.normal_flow = np.median(np.stack(flows, axis=0), axis=0).astype(np.float32)
        self.normal_magnitude = np.median(np.stack(magnitudes, axis=0), axis=0).astype(np.float32)

        # Đo thống kê residual baseline trên tập bình thường
        baseline_res = []
        for i in range(len(flows)):
            r = self.compute_residual(flows[i], magnitudes[i])
            baseline_res.append(r)

        base_arr = np.concatenate([r.ravel() for r in baseline_res])
        # Lọc các giá trị non-zero
        non_zero = base_arr[base_arr > 0]
        if len(non_zero) > 0:
            mean_val = float(np.mean(non_zero))
            std_val = float(np.std(non_zero))
            p95_val = float(np.percentile(non_zero, 95))
            p99_val = float(np.percentile(non_zero, 99))
        else:
            mean_val, std_val, p95_val, p99_val = 0.5, 0.5, 1.0, 2.0

        self.normal_stats = {
            "mean": mean_val,
            "std": std_val,
            "p95": p95_val,
            "p99": p99_val,
            "recommended_threshold": round(mean_val + 3.0 * std_val, 3),
        }

        if self.anomaly_threshold is None:
            self.anomaly_threshold = self.normal_stats["recommended_threshold"]

        return {
            "normal_flow": self.normal_flow.copy(),
            "normal_magnitude": self.normal_magnitude.copy(),
            "normal_stats": self.normal_stats,
        }

    def set_normal_template(
        self,
        normal_magnitude: np.ndarray,
        normal_flow: Optional[np.ndarray] = None,
    ) -> None:
        """Thiết lập mẫu chuẩn từ bên ngoài."""
        self.normal_magnitude = normal_magnitude.astype(np.float32, copy=True)
        if normal_flow is not None:
            self.normal_flow = normal_flow.astype(np.float32, copy=True)

    def compute_residual(
        self,
        flow: np.ndarray,
        magnitude: np.ndarray,
        normal_mag_override: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Bước 4: Motion Residual R_t = ||F_t - F_normal||

        Nếu residual_mode == 'vector' và có normal_flow:
            R_t = sqrt((u_t - u_normal)^2 + (v_t - v_normal)^2)
        Nếu residual_mode == 'magnitude' (hoặc chỉ có normal_magnitude):
            R_t = | ||F_t|| - F_normal ||
        """
        if self.residual_mode == "vector" and self.normal_flow is not None and normal_mag_override is None:
            u_diff = flow[..., 0] - self.normal_flow[..., 0]
            v_diff = flow[..., 1] - self.normal_flow[..., 1]
            residual = cv2.magnitude(u_diff.astype(np.float32), v_diff.astype(np.float32))
        else:
            ref_mag = normal_mag_override if normal_mag_override is not None else self.normal_magnitude
            if ref_mag is None:
                ref_mag = np.zeros_like(magnitude)
            residual = np.abs(magnitude - ref_mag)

        # Triệt tiêu nhiễu viền ngoài (mép chai, mặt nước trên, đáy dưới)
        h, w = residual.shape
        if self.ignore_border_ratio > 0:
            bx = int(w * self.ignore_border_ratio)
            if bx > 0:
                residual[:, :bx] = 0
                residual[:, -bx:] = 0

        if self.ignore_top_ratio > 0:
            top_y = int(h * self.ignore_top_ratio)
            if top_y > 0:
                residual[:top_y, :] = 0

        if self.ignore_bottom_ratio > 0:
            bot_y = int(h * (1.0 - self.ignore_bottom_ratio))
            if bot_y < h:
                residual[bot_y:, :] = 0

        return residual.astype(np.float32)


    def generate_anomaly_map(
        self, residual: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Bước 5: Tạo Motion Anomaly Map và Binary Mask từ Motion Residual.

        Returns:
            anomaly_map: Bản đồ liên tục chuẩn hóa [0, 255] (CV_8U)
            anomaly_mask: Mặt nạ nhị phân [0, 255] (CV_8U)
            heatmap: Ảnh bản đồ nhiệt màu Turbo/Jet (H, W, 3)
        """
        # Làm mịn nhẹ trường residual để gom cụm blob chuyển động
        smooth_res = cv2.GaussianBlur(residual, (5, 5), 0)

        # Motion anomaly map chuẩn hóa [0, 255]
        max_val = float(np.max(smooth_res))
        if max_val > 1e-6:
            anomaly_map = cv2.normalize(smooth_res, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        else:
            anomaly_map = np.zeros(smooth_res.shape, dtype=np.uint8)

        # Ngưỡng nhị phân
        _, raw_mask = cv2.threshold(
            smooth_res, self.anomaly_threshold, 255, cv2.THRESH_BINARY
        )
        raw_mask = raw_mask.astype(np.uint8)

        # Khử nhiễu đốm rời rạc và nối liền
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        anomaly_mask = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        anomaly_mask = cv2.morphologyEx(anomaly_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Color heatmap
        heatmap = cv2.applyColorMap(anomaly_map, cv2.COLORMAP_TURBO)

        return anomaly_map, anomaly_mask, heatmap

    def extract_anomaly_blobs(
        self, anomaly_mask: np.ndarray, residual: np.ndarray
    ) -> List[Dict[str, Any]]:
        """Trích xuất các đốm dị vật liên thông từ anomaly mask."""
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            anomaly_mask, connectivity=8
        )
        blobs = []
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_contour_area:
                continue

            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            cx, cy = centroids[i]

            comp_mask = (labels == i)
            comp_vals = residual[comp_mask]
            blobs.append({
                "label": i,
                "bbox": (x, y, w, h),
                "centroid": (float(cx), float(cy)),
                "area": area,
                "max_residual": float(np.max(comp_vals)) if len(comp_vals) > 0 else 0.0,
                "mean_residual": float(np.mean(comp_vals)) if len(comp_vals) > 0 else 0.0,
            })

        blobs.sort(key=lambda b: b["area"] * b["max_residual"], reverse=True)
        return blobs

    def process_pair(
        self,
        frame_curr: np.ndarray,
        frame_prev: np.ndarray,
        normal_mag_override: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """
        Thực thi trọn vẹn chuỗi xử lý cho 1 cặp khung hình liên tiếp:
        Registered frames -> Optical Flow -> Magnitude -> Motion Residual -> Anomaly Map
        """
        flow, flow_mag = self.compute_optical_flow(frame_curr, frame_prev)
        residual = self.compute_residual(flow, flow_mag, normal_mag_override=normal_mag_override)
        anomaly_map, anomaly_mask, heatmap = self.generate_anomaly_map(residual)
        blobs = self.extract_anomaly_blobs(anomaly_mask, residual)

        # Đo đạc chỉ số tín hiệu
        noise_floor = float(np.mean(residual))
        noise_std = float(np.std(residual))
        max_residual = float(np.max(residual))
        snr = (max_residual - noise_floor) / max(noise_std, 1e-4)

        return {
            "flow": flow,
            "flow_magnitude": flow_mag,
            "motion_residual": residual,
            "motion_anomaly_map": anomaly_map,
            "motion_anomaly_mask": anomaly_mask,
            "heatmap": heatmap,
            "blobs": blobs,
            "metrics": {
                "mean_flow_magnitude": float(np.mean(flow_mag)),
                "max_flow_magnitude": float(np.max(flow_mag)),
                "mean_motion_residual": noise_floor,
                "noise_std": noise_std,
                "max_motion_residual": max_residual,
                "snr": max(0.0, snr),
                "anomaly_pixel_count": int(np.count_nonzero(anomaly_mask)),
                "detected_blobs_count": len(blobs),
                "has_anomaly": len(blobs) > 0,
            },
        }
