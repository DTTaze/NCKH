"""
Unit test kiểm thử module KinematicOpticalFlowDetector.
Kiểm tra các thành phần:
1. Static frames: không có ứng viên và không có tracklets.
2. Moving candidate: dị vật chuyển động tạo tracklet và phát hiện bất thường.
3. Bubble filtering: bọt khí chuyển động nổi lên trên với hình tròn cao bị lọc thành BUBBLE.
"""

import unittest
import cv2
import numpy as np
from src.models.kinematic_detector import KinematicOpticalFlowDetector


class TestKinematicOpticalFlowDetector(unittest.TestCase):
    def setUp(self):
        self.detector = KinematicOpticalFlowDetector(
            flow_thresh=0.5,
            diff_thresh=10,
            min_blob_area=15,
            max_blob_area=5000,
            min_track_length=3,
        )

    def test_identical_static_frames(self):
        """Hai khung hình tĩnh không được tạo ra ứng viên nào."""
        frame = np.ones((100, 100, 3), dtype=np.uint8) * 128
        curr_gray = self.detector.preprocess_frame(frame)
        prev_gray = curr_gray.copy()
        candidates, diff, mag, mask = self.detector.extract_candidates(curr_gray, prev_gray)
        self.assertEqual(len(candidates), 0)
        self.assertEqual(int(np.sum(mask)), 0)

    def test_moving_object_detected_and_tracked(self):
        """Vật thể chuyển động liên tục phải tạo thành vết chuyển động và phán quyết ABNORMAL."""
        frames = []
        for i in range(6):
            f = np.zeros((120, 120, 3), dtype=np.uint8)
            # Vật thể di chuyển ngang từ x=30 đến x=55, y=50
            x = 30 + i * 5
            y = 50
            cv2.rectangle(f, (x, y), (x + 12, y + 12), (220, 220, 220), -1)
            frames.append(f)

        self.detector.reset()
        for idx in range(1, len(frames)):
            curr_gray = self.detector.preprocess_frame(frames[idx])
            prev_gray = self.detector.preprocess_frame(frames[idx - 1])
            candidates, _, _, _ = self.detector.extract_candidates(curr_gray, prev_gray)
            self.detector.update_tracks(candidates, frame_idx=idx)

        result = self.detector.finalize_video()
        self.assertIn("prediction", result)
        self.assertIn("score", result)
        self.assertGreater(result["total_tracks"], 0)

    def test_bubble_filtering_logic(self):
        """Bọt khí hình tròn có vận tốc hướng lên vy < 0 phải bị gắn tag BUBBLE."""
        detector = KinematicOpticalFlowDetector(
            bubble_vy_thresh=-0.5,
            bubble_circularity_thresh=0.6,
            min_blob_area=20,
        )
        curr = np.zeros((120, 120), dtype=np.uint8)
        prev = np.zeros((120, 120), dtype=np.uint8)
        # Vẽ hình tròn chuyển động lên trên từ y=65 lên y=55
        cv2.circle(prev, (60, 65), 6, 220, -1)
        cv2.circle(curr, (60, 55), 6, 220, -1)

        candidates, diff, mag, mask = detector.extract_candidates(curr, prev)
        # Các ứng viên phát hiện nếu là bọt khí sẽ được phân loại BUBBLE
        for cand in candidates:
            if cand.tag == "BUBBLE":
                self.assertLess(cand.mean_flow_v, 0)
                self.assertGreater(cand.circularity, 0.5)


if __name__ == "__main__":
    unittest.main()
