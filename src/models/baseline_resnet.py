"""
Mô hình Baseline: Trích xuất đặc trưng với ResNet-50 kết hợp k-NN Memory Bank.
"""

import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
from sklearn.neighbors import NearestNeighbors

class ResNetMemoryBank(nn.Module):
    """
    Backbone ResNet-50 trích xuất embedding vector và tính toán khoảng cách bất thường
    đối với Memory Bank các mẫu chuẩn (Normal bottle samples).
    """
    def __init__(self, backbone="resnet50", pretrained=True, k_neighbors=5):
        super(ResNetMemoryBank, self).__init__()
        base_model = getattr(models, backbone)(weights="DEFAULT" if pretrained else None)
        
        # Bỏ fully connected layer cuối để lấy feature maps
        self.features = nn.Sequential(*list(base_model.children())[:-2])
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.k_neighbors = k_neighbors
        self.memory_bank = None
        self.knn = None

    def forward(self, x):
        feat = self.features(x)
        feat = self.avgpool(feat)
        feat = torch.flatten(feat, 1)
        return feat

    def fit_memory_bank(self, normal_embeddings: np.ndarray):
        """
        Lưu embedding của các ảnh bình thường vào Memory Bank và huấn luyện k-NN.
        """
        self.memory_bank = normal_embeddings
        self.knn = NearestNeighbors(n_neighbors=self.k_neighbors, metric="euclidean")
        self.knn.fit(self.memory_bank)

    def compute_anomaly_score(self, test_embeddings: np.ndarray):
        """
        Tính điểm bất thường dựa trên khoảng cách trung bình đến k láng giềng gần nhất.
        """
        if self.knn is None:
            raise ValueError("Memory Bank chưa được khởi tạo. Hãy gọi fit_memory_bank trước.")
        distances, _ = self.knn.kneighbors(test_embeddings)
        scores = np.mean(distances, axis=1)
        return scores
