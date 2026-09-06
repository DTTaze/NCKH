"""
Mô hình Phân tích Động học & Bám vết Quỹ đạo Dị vật trong Chai Nước Đứng Yên.
Phương pháp: MOG2 Background Subtraction + Dense Farneback Optical Flow + Centroid Tracking.
"""

import cv2
import numpy as np

class BottleMotionTracker:
    def __init__(self, history=500, var_threshold=25, min_area=40, max_area=5000, metric_scale=0.05):
        self.history = history
        self.var_threshold = var_threshold
        self.min_area = min_area
        self.max_area = max_area
        self.metric_scale = metric_scale  # Hệ số pixel -> mm

        # Trừ nền MOG2
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.history,
            varThreshold=self.var_threshold,
            detectShadows=False
        )
        self.prev_gray = None
        self.trajectory = []  # Lưu [(x, y, vx, vy, speed_mm_s, frame_idx)]

    def process_frame(self, frame, frame_idx, fps=30):
        """
        Xử lý 1 frame: Trừ nền, tính trường quang lưu, trích xuất bounding box và bám vết tâm dị vật.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        # 1. Trừ nền thích nghi
        fg_mask = self.bg_subtractor.apply(gray_blur)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_DILATE, kernel)

        # 2. Quang lưu Farneback
        speed_flow = 0.0
        vx, vy = 0.0, 0.0
        if self.prev_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray, gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            speed_flow = np.mean(mag)

        self.prev_gray = gray

        # 3. Tìm contours dị vật
        contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_centroid = None

        valid_contours = [c for c in contours if self.min_area <= cv2.contourArea(c) <= self.max_area]
        if valid_contours:
            c = max(valid_contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(c)
            best_box = (x, y, w, h)
            best_centroid = (int(x + w / 2), int(y + h / 2))

            # Tính vận tốc dựa trên bước dịch chuyển centroid
            if len(self.trajectory) > 0 and self.trajectory[-1][0] is not None:
                prev_x, prev_y = self.trajectory[-1][0], self.trajectory[-1][1]
                dx = best_centroid[0] - prev_x
                dy = best_centroid[1] - prev_y
                dt = 1.0 / max(fps, 1)
                vx = (dx * self.metric_scale) / dt
                vy = (dy * self.metric_scale) / dt
                speed_mm_s = np.sqrt(vx**2 + vy**2)
            else:
                speed_mm_s = 0.0

            self.trajectory.append((best_centroid[0], best_centroid[1], vx, vy, speed_mm_s, frame_idx))
        else:
            self.trajectory.append((None, None, 0.0, 0.0, 0.0, frame_idx))

        return {
            "fg_mask": fg_clean,
            "bounding_box": best_box,
            "centroid": best_centroid,
            "speed_mm_s": speed_mm_s if best_centroid else 0.0,
            "speed_flow": speed_flow
        }
