"""
Unit test kiểm thử module OpticalFlowAnomalyDetector trong src/models/optical_flow.py.
Kiểm tra:
1. Hai khung hình tĩnh giống nhau cho residual = 0 và không có dị vật.
2. Dị vật chuyển động tạo flow magnitude và trích xuất anomaly blobs.
3. Học mẫu chuyển động chuẩn F_normal và trừ khử dòng chảy nền.
4. Cơ chế loại bỏ nhiễu mép (border/top ignore ratio).
"""

import unittest
import cv2
import numpy as np
from src.models.optical_flow import OpticalFlowAnomalyDetector


class TestOpticalFlowAnomalyDetector(unittest.TestCase):
    def setUp(self):
        self.detector = OpticalFlowAnomalyDetector(
            anomaly_threshold=0.5,
            blur_ksize=0,
            ignore_border_ratio=0.0,
            ignore_top_ratio=0.0,
            ignore_bottom_ratio=0.0,
        )

    def test_static_frames_have_zero_motion_residual(self):
        """Khung hình đứng yên không sinh ra chuyển động quang lưu hay dị thường."""
        frame = np.ones((64, 64, 3), dtype=np.uint8) * 100
        result = self.detector.process_pair(frame, frame)
        self.assertTrue(np.allclose(result["flow_magnitude"], 0.0))
        self.assertTrue(np.allclose(result["motion_residual"], 0.0))
        self.assertEqual(result["metrics"]["anomaly_pixel_count"], 0)
        self.assertEqual(len(result["blobs"]), 0)

    def test_moving_object_detected_as_anomaly(self):
        """Vật thể chuyển động tương phản cao sinh ra trường quang lưu và phát hiện đốm dị vật."""
        prev = np.zeros((80, 80, 3), dtype=np.uint8)
        curr = prev.copy()
        # Vẽ vật thể di chuyển vị trí
        cv2.rectangle(prev, (20, 20), (35, 35), (200, 200, 200), -1)
        cv2.rectangle(curr, (25, 20), (40, 35), (200, 200, 200), -1)

        result = self.detector.process_pair(curr, prev)
        self.assertGreater(result["metrics"]["max_flow_magnitude"], 0.0)
        self.assertGreater(result["metrics"]["anomaly_pixel_count"], 0)
        self.assertTrue(result["metrics"]["has_anomaly"])

    def test_normal_template_subtraction(self):
        """Mẫu bình thường F_normal giúp trừ khử chuyển động nền lặp lại."""
        frames = []
        for i in range(3):
            f = np.zeros((64, 64, 3), dtype=np.uint8)
            f[:, i * 2 : (i + 1) * 2] = 150
            frames.append(f)

        fit_res = self.detector.fit_normal_flow(frames)
        self.assertIn("normal_magnitude", fit_res)
        self.assertIsNotNone(self.detector.normal_magnitude)

        # Khi đưa frame có chuyển động giống nền, residual tiệm cận 0
        flow, mag = self.detector.compute_optical_flow(frames[1], frames[0])
        res = self.detector.compute_residual(flow, mag)
        self.assertAlmostEqual(float(np.mean(res)), 0.0, delta=1.0)

    def test_border_and_top_ignore_ratio(self):
        """Vùng mép trên và viền được triệt tiêu khi kích hoạt ignore ratios."""
        det = OpticalFlowAnomalyDetector(
            ignore_top_ratio=0.2,
            ignore_border_ratio=0.1,
        )
        flow = np.ones((100, 100, 2), dtype=np.float32)
        mag = np.ones((100, 100), dtype=np.float32) * 5.0
        res = det.compute_residual(flow, mag)

        # 20 hàng đầu tiên phải bằng 0
        self.assertEqual(float(np.sum(res[:20, :])), 0.0)
        # 10 cột mép trái và phải phải bằng 0
        self.assertEqual(float(np.sum(res[:, :10])), 0.0)
        self.assertEqual(float(np.sum(res[:, -10:])), 0.0)


if __name__ == "__main__":
    unittest.main()
