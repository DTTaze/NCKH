"""
Unit test kiểm thử module dữ liệu và kiến trúc mô hình NCKH.
"""

import os
import unittest

try:
    import torch
    from src.models.baseline_resnet import ResNetMemoryBank
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from src.utils.metrics import compute_classification_metrics

class TestNCKHPipeline(unittest.TestCase):
    def test_metrics_computation(self):
        y_true = [0, 1, 0, 1, 1, 0]
        y_pred = [0, 1, 0, 0, 1, 0]
        res = compute_classification_metrics(y_true, y_pred)
        self.assertIn("accuracy", res)
        self.assertIn("f1_score", res)
        self.assertGreater(res["accuracy"], 0.5)

    def test_baseline_resnet_forward(self):
        if not TORCH_AVAILABLE:
            self.skipTest("PyTorch chưa được cài đặt trong môi trường Python cục bộ.")
        model = ResNetMemoryBank(backbone="resnet18", pretrained=False)
        dummy_input = torch.randn(2, 3, 224, 224)
        out = model(dummy_input)
        self.assertEqual(out.shape[0], 2)
        self.assertEqual(out.shape[1], 512)

if __name__ == "__main__":
    unittest.main()
