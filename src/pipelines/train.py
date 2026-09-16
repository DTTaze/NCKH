"""
Pipeline huấn luyện mô hình Spatio-Temporal Video Anomaly Detection (3D-CNN / R(2+1)D).
"""

import os
import yaml
import argparse

try:
    import torch
    import torch.nn as nn
    from src.models.spatio_temporal_vad import SpatioTemporalVAD
    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    SpatioTemporalVAD = None
    TORCH_AVAILABLE = False

from src.utils.logger import setup_logger

def train_model(config_path="configs/sota_vad_config.yaml"):
    logger = setup_logger(name="TrainVAD")
    if not TORCH_AVAILABLE:
        logger.error("PyTorch chưa được cài đặt trong môi trường hiện tại. Vui lòng cài đặt 'torch' và 'torchvision' để huấn luyện.")
        return
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Sử dụng thiết bị huấn luyện: {device}")

    model_cfg = cfg.get("model", {})
    train_cfg = cfg.get("training", {})

    model = SpatioTemporalVAD(
        architecture=model_cfg.get("architecture", "r2plus1d_18"),
        num_classes=model_cfg.get("num_classes", 2),
        pretrained=model_cfg.get("pretrained", True)
    ).to(device)

    _criterion = nn.CrossEntropyLoss()
    _optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.get("learning_rate", 1e-4))

    save_dir = cfg.get("checkpoints", {}).get("save_dir", "experiments/checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    logger.info("Pipeline huấn luyện sẵn sàng. Thiết lập DataLoader và bắt đầu Epochs khi có dữ liệu đã dán nhãn.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sota_vad_config.yaml")
    args = parser.parse_args()
    train_model(args.config)
