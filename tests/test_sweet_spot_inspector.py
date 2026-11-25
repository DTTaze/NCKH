"""Unit tests cho module SweetSpotInspector (Sweet-Spot Virtual Trigger + Top-K Fusion)."""

import unittest
from typing import Optional, Tuple

import cv2
import numpy as np

from src.models.sweet_spot_inspector import SweetSpotInspector


class _DummyPatchCore:
    def __init__(self, threshold: float = 0.5, score_by_mean_blue: bool = True) -> None:
        self.threshold = threshold
        self.score_by_mean_blue = score_by_mean_blue
        self.calls = 0

    def predict(
        self, crop_rgb: np.ndarray, crop_mask: Optional[np.ndarray] = None
    ) -> Tuple[float, np.ndarray]:
        self.calls += 1
        # Dùng kênh R của crop để giả lập điểm anomaly xác định từ test frame
        val = float(crop_rgb[..., 0].mean()) / 255.0
        hm = np.full((224, 224), val, dtype=np.float32)
        return val, hm


def _make_synthetic_frames(
    positions_x: list[int],
    anomaly_indices: set[int] | None = None,
    blur_indices: set[int] | None = None,
    w: int = 320,
    h: int = 240,
    box_size: int = 60,
):
    anomaly_indices = anomaly_indices or set()
    blur_indices = blur_indices or set()
    frames = []
    bboxes = []
    for i, cx in enumerate(positions_x):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        x1 = cx - box_size // 2
        y1 = h // 2 - box_size // 2
        x2 = x1 + box_size
        y2 = y1 + box_size

        # Kênh R (index 2 trong BGR) quyết định điểm dummy PatchCore
        r_val = 220 if i in anomaly_indices else 40
        cv2.rectangle(frame, (max(0, x1), max(0, y1)), (min(w, x2), min(h, y2)), (60, 120, r_val), -1)
        # Vẽ họa tiết sắc nét để đo Laplacian variance
        cv2.circle(frame, (cx, h // 2), 14, (255, 255, r_val), 2)
        if i in blur_indices:
            frame = cv2.GaussianBlur(frame, (15, 15), 5)

        frames.append(frame)
        bboxes.append((max(0, x1), max(0, y1), min(w, x2), min(h, y2)))
    return frames, bboxes


class TestSweetSpotInspector(unittest.TestCase):
    def test_bottom_filters_edges_and_runs_patchcore_only_topk(self):
        # 9 frame chạy từ x=15 (chạm biên) qua tâm (x=160) tới x=305 (chạm biên)
        xs = [15, 40, 100, 130, 160, 190, 220, 280, 305]
        frames, bboxes = _make_synthetic_frames(xs)

        def fake_extractor(frame_bgr, _yolo, **_kwargs):
            # Tìm index khớp với frame
            idx = next(i for i, f in enumerate(frames) if f is frame_bgr)
            x1, y1, x2, y2 = bboxes[idx]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            crop = cv2.resize(rgb[y1:y2, x1:x2], (512, 512))
            return {
                "has_detection": True,
                "crop_rgb": crop,
                "crop_mask": None,
                "mask_u8": None,
                "bbox": (x1, y1, x2, y2),
                "seg_conf": 0.92,
            }

        pc = _DummyPatchCore(threshold=0.5)
        inspector = SweetSpotInspector(view_type="bottom", top_k=3)
        res = inspector.inspect_frames(
            frames, yolo_model=object(), patchcore_model=pc, roi_extractor=fake_extractor
        )

        self.assertEqual(res["status"], "PASSED")
        self.assertFalse(res["is_abnormal"])
        # PatchCore chỉ được gọi đúng 3 lần (Top-3) thay vì 9 lần
        self.assertEqual(pc.calls, 3)
        self.assertEqual(len(res["selected_cards"]), 3)
        # Các frame được chọn phải nằm trong Sweet-Spot (không lấy rìa 0, 1, 7, 8)
        chosen_idxs = [c["frame_idx"] for c in res["selected_cards"]]
        self.assertTrue(all(idx in {2, 3, 4, 5, 6} for idx in chosen_idxs))

    def test_bottom_ignores_single_frame_glare_noise(self):
        xs = [130, 160, 190]
        # Chỉ 1 frame bị nhiễu cao (index 0), 2 frame còn lại bình thường -> Median phải PASS
        frames, bboxes = _make_synthetic_frames(xs, anomaly_indices={0})

        def fake_extractor(frame_bgr, _yolo, **_kwargs):
            idx = next(i for i, f in enumerate(frames) if f is frame_bgr)
            x1, y1, x2, y2 = bboxes[idx]
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            crop = cv2.resize(rgb[y1:y2, x1:x2], (512, 512))
            return {
                "has_detection": True,
                "crop_rgb": crop,
                "crop_mask": None,
                "mask_u8": None,
                "bbox": (x1, y1, x2, y2),
                "seg_conf": 0.90,
            }

        pc = _DummyPatchCore(threshold=0.5)
        inspector = SweetSpotInspector(view_type="bottom", top_k=3)
        res = inspector.inspect_frames(
            frames, yolo_model=object(), patchcore_model=pc, roi_extractor=fake_extractor
        )
        self.assertEqual(res["status"], "PASSED")

    def test_water_surface_requires_two_frames_for_defect(self):
        xs = [110, 135, 160, 185, 210]

        def make_extractor(frames_list, bboxes_list):
            def _ext(frame_bgr, _yolo, **_kwargs):
                idx = next(i for i, f in enumerate(frames_list) if f is frame_bgr)
                x1, y1, x2, y2 = bboxes_list[idx]
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                crop = cv2.resize(rgb[y1:y2, x1:x2], (512, 512))
                return {
                    "has_detection": True,
                    "crop_rgb": crop,
                    "crop_mask": None,
                    "mask_u8": None,
                    "bbox": (x1, y1, x2, y2),
                    "seg_conf": 0.90,
                }
            return _ext

        # Trường hợp 1: Chỉ 1 frame lóa sáng -> PASSED
        frames1, bboxes1 = _make_synthetic_frames(xs, anomaly_indices={2})
        pc1 = _DummyPatchCore(threshold=0.5)
        inspector = SweetSpotInspector(view_type="water_surface", top_k=5)
        res1 = inspector.inspect_frames(
            frames1, yolo_model=object(), patchcore_model=pc1, roi_extractor=make_extractor(frames1, bboxes1)
        )
        self.assertEqual(res1["status"], "PASSED")

        # Trường hợp 2: 2/5 frame phát hiện dị vật -> DEFECTIVE
        frames2, bboxes2 = _make_synthetic_frames(xs, anomaly_indices={1, 3})
        pc2 = _DummyPatchCore(threshold=0.5)
        res2 = inspector.inspect_frames(
            frames2, yolo_model=object(), patchcore_model=pc2, roi_extractor=make_extractor(frames2, bboxes2)
        )
        self.assertEqual(res2["status"], "DEFECTIVE")
        self.assertTrue(res2["is_abnormal"])


if __name__ == "__main__":
    unittest.main()
