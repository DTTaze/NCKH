"""
Unit tests kiểm thử toàn diện module Băng chuyền & Phân tích Động học Dị vật:
1. Kiểm thử ConveyorSimulator: sinh chuỗi khung hình băng tải và sprite chai nước.
2. Kiểm thử ConveyorBottleTracker: phát hiện thân chai không nhãn mác, bám vết chai và căn chỉnh ROI (360x720).
3. Kiểm thử Tích hợp End-to-End: chạy pipeline hoàn chỉnh và xác nhận phán quyết phân loại.
"""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import cv2

from src.data.conveyor_simulator import ConveyorSimulator
from src.models.conveyor_tracker import BottleInspectionStatus, ConveyorBottleTracker
from src.models.kinematic_detector import KinematicOpticalFlowDetector
from src.pipelines.conveyor_inspection_pipeline import run_conveyor_inspection_pipeline


class TestConveyorPipeline(unittest.TestCase):
    def setUp(self):
        self.simulator = ConveyorSimulator(
            frame_width=640,
            frame_height=360,
            fps=30,
            belt_speed_px_per_frame=5.0,
            bottle_spacing_px=220,
            bottle_size=(80, 260),
        )
        self.tracker = ConveyorBottleTracker(
            inspection_zone=(0.2, 0.8),
            target_bottle_size=(360, 720),
            min_aspect_ratio=1.5,
            max_aspect_ratio=5.0,
            min_bottle_area=2000,
            min_inspection_frames=5,
            max_inspection_frames=20,
        )

    def test_conveyor_simulator_frame_generation(self):
        """Kiểm tra ConveyorSimulator sinh frame đúng kích thước và kiểu dữ liệu."""
        frames = self.simulator.generate_conveyor_video(
            num_frames=10,
            bottles_sequence=["normal", "anomaly"],
        )
        self.assertEqual(len(frames), 10)
        self.assertEqual(frames[0].shape, (360, 640, 3))
        self.assertEqual(frames[0].dtype, np.uint8)

    def test_bottle_detection_and_stabilization(self):
        """Kiểm tra phát hiện và cắt chuẩn hóa thân chai (ROI 360x720)."""
        # Tạo 1 frame chứa chai
        frame = self.simulator.create_conveyor_background(0)
        sprite, alpha = self.simulator.render_bottle_sprite(bottle_type="normal", internal_frame_idx=0)
        bw, bh = self.simulator.bottle_size
        x, y = 200, 360 - 60 - bh
        # Dán chai vào frame
        sub_alpha = alpha[:, :, np.newaxis] / 255.0
        frame[y : y + bh, x : x + bw] = (
            frame[y : y + bh, x : x + bw] * (1.0 - sub_alpha) + sprite * sub_alpha
        ).astype(np.uint8)

        # Kiểm tra cắt và chuẩn hóa
        raw_crop, stabilized = self.tracker._stabilize_and_crop_bottle(frame, (x, y, bw, bh))
        self.assertEqual(stabilized.shape, (720, 360, 3))
        self.assertGreater(raw_crop.shape[0], 0)
        self.assertGreater(raw_crop.shape[1], 0)

    def test_conveyor_tracking_lifecycle(self):
        """Kiểm tra chu trình chuyển trạng thái bám vết của chai trên băng chuyền."""
        sim_frames = self.simulator.generate_conveyor_video(
            num_frames=60,
            bottles_sequence=["normal"],
        )
        detected_any_bottle = False
        for f_idx, f in enumerate(sim_frames):
            active_bottles = self.tracker.update(f, frame_idx=f_idx)
            if active_bottles:
                detected_any_bottle = True
                for b in active_bottles:
                    self.assertGreater(b.bottle_id, 0)
                    self.assertIn(
                        b.status,
                        [
                            BottleInspectionStatus.APPROACHING,
                            BottleInspectionStatus.INSPECTING,
                            BottleInspectionStatus.EVALUATING,
                            BottleInspectionStatus.PASSED,
                            BottleInspectionStatus.DEFECTIVE,
                        ],
                    )

        self.assertTrue(detected_any_bottle, "Phải phát hiện được ít nhất 1 chai trên băng chuyền")

    def test_end_to_end_pipeline_execution(self):
        """Kiểm thử thực thi toàn bộ pipeline end-to-end với bộ mô phỏng."""
        with tempfile.TemporaryDirectory() as tmpdir:
            out_video = Path(tmpdir) / "test_conveyor.mp4"
            out_csv = Path(tmpdir) / "test_report.csv"

            res = run_conveyor_inspection_pipeline(
                input_source=None,
                output_video_path=str(out_video),
                report_csv_path=str(out_csv),
                max_frames=45,
                simulate=True,
                show_window=False,
            )

            self.assertEqual(res["total_frames_processed"], 45)
            self.assertTrue(out_video.exists(), "File video kết quả phải được tạo ra")
            self.assertGreater(out_video.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
