"""
Pipeline huấn luyện mô hình Spatio-Temporal Video Anomaly Detection (3D-CNN / R(2+1)D).
"""

import os
import yaml
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from src.data.dataset import VideoClipDataset
from src.data.transforms import get_video_transforms
from src.models.spatio_temporal_vad import SpatioTemporalVAD
from src.utils.logger import setup_logger

def train_model(config_path="configs/sota_vad_config.yaml"):
    logger = setup_logger(name="TrainVAD")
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

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.get("learning_rate", 1e-4))

    save_dir = cfg.get("checkpoints", {}).get("save_dir", "experiments/checkpoints")
    os.makedirs(save_dir, exist_ok=True)
    logger.info("Pipeline huấn luyện sẵn sàng. Thiết lập DataLoader và bắt đầu Epochs khi có dữ liệu đã dán nhãn.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/sota_vad_config.yaml")
    args = parser.parse_args()
    train_model(args.config)
