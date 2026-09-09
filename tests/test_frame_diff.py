"""
Unit test kiểm thử module Frame Difference Detector.
Kiểm tra 5 bước:
1. Frame Difference
2. Threshold
3. Morphology
4. Connected Components
5. Candidate Selection
"""

import unittest
import cv2
import numpy as np
from src.models.frame_diff import FrameDifferenceDetector, OpticalFlowMotionAnomalyDetector


class TestFrameDifferenceDetector(unittest.TestCase):
    def setUp(self):
        self.detector = FrameDifferenceDetector(
            threshold=20,
            morph_kernel_size=3,
            min_area=15,
            max_area=5000,
            blur_ksize=0,  # tắt blur để test pixel chính xác
        )

    def test_identical_frames_yield_zero_signal(self):
        """Khung hình giống hệt nhau không được tạo ra ứng viên nào."""
        frame1 = np.ones((100, 100, 3), dtype=np.uint8) * 128
        frame2 = frame1.copy()

        res = self.detector.process_pair(frame2, frame1)
        self.assertEqual(len(res["candidates"]), 0)
        self.assertEqual(res["metrics"]["candidate_count"], 0)
        self.assertEqual(res["metrics"]["noise_floor"], 0.0)

    def test_moving_foreign_object_detected_as_candidate(self):
        """Dị vật di chuyển với độ tương phản cao phải được phát hiện thành Candidate."""
        frame1 = np.zeros((120, 120, 3), dtype=np.uint8)
        frame2 = frame1.copy()

        # Tạo dị vật kích thước 10x10 ở vị trí (50, 50) có độ chênh lệch cường độ 200
        frame2[50:60, 50:60] = 200

        res = self.detector.process_pair(frame2, frame1)

        self.assertGreaterEqual(len(res["candidates"]), 1)
        cand = res["candidates"][0]
        self.assertEqual(cand["area"], 100)  # 10x10
        self.assertAlmostEqual(cand["mean_signal"], 200.0, delta=1.0)
        self.assertGreater(res["metrics"]["snr"], 5.0)

    def test_small_noise_filtered_out_by_min_area(self):
        """Nhiễu hạt muối tiêu nhỏ hơn min_area phải bị loại bỏ."""
        frame1 = np.zeros((100, 100, 3), dtype=np.uint8)
        frame2 = frame1.copy()

        # Tạo đốm nhiễu 2x2 = 4 pixels (nhỏ hơn min_area = 15)
        frame2[10:12, 10:12] = 255

        res = self.detector.process_pair(frame2, frame1)
        self.assertEqual(len(res["candidates"]), 0)

    def test_stream_process_frame(self):
        """Kiểm thử stream qua process_frame liên tục."""
        f0 = np.zeros((80, 80, 3), dtype=np.uint8)
        f1 = f0.copy()
        f1[20:30, 20:30] = 180

        res0 = self.detector.process_frame(f0)
        self.assertIsNone(res0)  # Khung đầu tiên đóng vai trò prev_frame

        res1 = self.detector.process_frame(f1)
        self.assertIsNotNone(res1)
        self.assertGreaterEqual(len(res1["candidates"]), 1)


class TestOpticalFlowMotionAnomalyDetector(unittest.TestCase):
    def test_static_frames_have_zero_motion_residual(self):
        detector = OpticalFlowMotionAnomalyDetector(anomaly_threshold=0.1, blur_ksize=0)
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        result = detector.process_pair(frame, frame)
        self.assertTrue(np.allclose(result["flow_magnitude"], 0.0))
        self.assertTrue(np.allclose(result["motion_residual"], 0.0))
        self.assertEqual(result["metrics"]["anomaly_pixel_count"], 0)

    def test_normal_template_is_subtracted_from_flow_magnitude(self):
        detector = OpticalFlowMotionAnomalyDetector(anomaly_threshold=0.01, blur_ksize=0)
        prev = np.zeros((80, 80), dtype=np.uint8)
        curr = prev.copy()
        cv2.rectangle(curr, (25, 25), (39, 39), 255, -1)
        _, magnitude = detector.compute_flow_magnitude(curr, prev)
        result = detector.process_pair(curr, prev, normal_flow_magnitude=magnitude)
        self.assertTrue(np.allclose(result["motion_residual"], 0.0, atol=1e-5))
        self.assertEqual(result["metrics"]["anomaly_pixel_count"], 0)


if __name__ == "__main__":
    unittest.main()
