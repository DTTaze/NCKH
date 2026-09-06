"""
Mô hình Deep Learning Video Anomaly Detection (Spatio-Temporal VAD).
Sử dụng kiến trúc 3D ResNet / R(2+1)D trích xuất đặc trưng không-thời gian từ clip video.
"""

import torch
import torch.nn as nn
import torchvision.models.video as video_models

class SpatioTemporalVAD(nn.Module):
    def __init__(self, architecture="r2plus1d_18", num_classes=2, pretrained=True, dropout=0.5):
        super(SpatioTemporalVAD, self).__init__()
        if hasattr(video_models, architecture):
            model_fn = getattr(video_models, architecture)
            self.backbone = model_fn(weights="DEFAULT" if pretrained else None)
        else:
            self.backbone = video_models.r2plus1d_18(weights="DEFAULT" if pretrained else None)

        # Thay thế classifier head
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        """
        Input shape: (B, C, T, H, W)
        Output shape: (B, num_classes)
        """
        return self.backbone(x)
