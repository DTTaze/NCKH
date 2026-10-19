"""
PaDiM (Patch Distribution Modeling) Implementation in PyTorch.
Extracts patch embeddings from ResNet backbone, fits a Gaussian distribution (mean, cov)
on normal bottle liquid samples, and computes Mahalanobis distance for anomaly detection.
Reference: Defard et al., "PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization", ICPR 2020.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
from typing import Tuple, Optional, Dict, Any, List
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights


class PaDiM:
    """
    PaDiM Anomaly Detector using ResNet18 backbone.
    """

    def __init__(
        self,
        d_dim: int = 100,
        img_size: Tuple[int, int] = (224, 224),
        device: Optional[str] = "cpu",
        random_seed: int = 1024,
    ):
        self.d_dim = d_dim
        self.img_size = img_size
        self.device = torch.device(device if device is not None else "cpu")

        self.random_seed = random_seed
        self._init_model()

        # Transform for input images (ImageNet normalization)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        # Distribution statistics learned from normal samples
        self.mean: Optional[torch.Tensor] = None        # Shape: (D, H_feat, W_feat)
        self.inv_cov: Optional[torch.Tensor] = None    # Shape: (H_feat * W_feat, D, D)
        self.feature_shape: Optional[Tuple[int, int]] = None
        self.threshold: float = 15.0                   # Ngưỡng phân biệt normal vs defect (cập nhật sau khi train)

    def _init_model(self):
        # Load pretrained ResNet18
        self.model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.to(self.device)

        # Hook layers: layer1, layer2, layer3
        self.features = []

        def hook(module, input, output):
            self.features.append(output)

        self.model.layer1[-1].register_forward_hook(hook)
        self.model.layer2[-1].register_forward_hook(hook)
        self.model.layer3[-1].register_forward_hook(hook)

        # Total channels = 64 (layer1) + 128 (layer2) + 256 (layer3) = 448
        total_channels = 64 + 128 + 256
        torch.manual_seed(self.random_seed)
        self.idx = torch.randperm(total_channels)[: self.d_dim]

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Feedforward image tensor and extract multi-scale patch embeddings.
        Args:
            x: Tensor of shape (B, 3, H, W)
        Returns:
            Concatenated and downsampled embedding tensor of shape (B, d_dim, H_feat, W_feat)
        """
        self.features.clear()
        with torch.no_grad():
            _ = self.model(x)

        f1, f2, f3 = self.features
        # Upsample all feature maps to layer1 spatial resolution
        h_feat, w_feat = f1.shape[2], f1.shape[3]
        f2 = F.interpolate(f2, size=(h_feat, w_feat), mode="bilinear", align_corners=False)
        f3 = F.interpolate(f3, size=(h_feat, w_feat), mode="bilinear", align_corners=False)

        # Concatenate: (B, 448, h_feat, w_feat)
        cat_features = torch.cat([f1, f2, f3], dim=1)

        # Random dimension reduction
        idx_device = self.idx.to(cat_features.device)
        selected_features = torch.index_select(cat_features, 1, idx_device)
        return selected_features  # (B, d_dim, h_feat, w_feat)

    def fit(self, normal_images: List[np.ndarray], epsilon: float = 0.01) -> Dict[str, Any]:
        """
        Fit multivariate Gaussian distributions on patch features from normal liquid images.
        """
        if not normal_images:
            raise ValueError("Danh sách normal_images rỗng!")

        feature_list = []
        batch_size = 16

        for i in range(0, len(normal_images), batch_size):
            batch_imgs = normal_images[i : i + batch_size]
            tensors = []
            for img in batch_imgs:
                # Convert BGR (OpenCV) to RGB
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                tensors.append(self.transform(rgb))
            batch_tensor = torch.stack(tensors).to(self.device)
            feats = self.extract_features(batch_tensor)  # (B, D, Hf, Wf)
            feature_list.append(feats.cpu())

        all_feats = torch.cat(feature_list, dim=0)  # (N, D, Hf, Wf)
        N, D, Hf, Wf = all_feats.shape
        self.feature_shape = (Hf, Wf)

        # Compute Mean: (D, Hf, Wf)
        self.mean = torch.mean(all_feats, dim=0)

        # Compute Covariance per patch: (Hf * Wf, D, D)
        all_feats_flat = all_feats.view(N, D, Hf * Wf).permute(2, 0, 1)  # (P, N, D)
        mean_flat = self.mean.view(D, Hf * Wf).permute(1, 0).unsqueeze(1) # (P, 1, D)

        diff = all_feats_flat - mean_flat  # (P, N, D)
        cov = torch.bmm(diff.transpose(1, 2), diff) / max(1, N - 1)  # (P, D, D)

        # Regularization: add epsilon * I
        identity = torch.eye(D).unsqueeze(0).repeat(Hf * Wf, 1, 1)
        cov_reg = cov + epsilon * identity

        # Compute Inverse Covariance: (P, D, D)
        self.inv_cov = torch.linalg.pinv(cov_reg)

        return {
            "num_samples": N,
            "feature_dim": D,
            "patch_grid": (Hf, Wf),
        }

    def predict(self, liquid_bgr: np.ndarray, gaussian_sigma: float = 4.0) -> Tuple[float, np.ndarray]:
        """
        Run inference on a single Liquid ROI image.
        Args:
            liquid_bgr: Crop image in BGR format (any original resolution)
            gaussian_sigma: Smoothing kernel sigma for anomaly heatmap
        Returns:
            anomaly_score: float (max anomaly value)
            anomaly_map: 2D numpy float32 array scaled to original liquid_bgr resolution (H, W)
        """
        if self.mean is None or self.inv_cov is None:
            raise RuntimeError("Mô hình PaDiM chưa được fit/load trọng số!")

        orig_h, orig_w = liquid_bgr.shape[:2]
        rgb = cv2.cvtColor(liquid_bgr, cv2.COLOR_BGR2RGB) if len(liquid_bgr.shape) == 3 else cv2.cvtColor(liquid_bgr, cv2.COLOR_GRAY2RGB)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        feat = self.extract_features(tensor).cpu()  # (1, D, Hf, Wf)
        _, D, Hf, Wf = feat.shape

        # Compute Mahalanobis distance per patch
        feat_flat = feat.view(D, Hf * Wf).permute(1, 0)  # (P, D)
        mean_flat = self.mean.view(D, Hf * Wf).permute(1, 0)  # (P, D)

        diff = (feat_flat - mean_flat).unsqueeze(-1)  # (P, D, 1)
        inv_cov = self.inv_cov  # (P, D, D)

        # dist_sq = diff^T @ inv_cov @ diff
        dist_sq = torch.bmm(diff.transpose(1, 2), torch.bmm(inv_cov, diff)).squeeze()  # (P,)
        dist = torch.sqrt(torch.clamp(dist_sq, min=0.0)).view(1, 1, Hf, Wf)  # (1, 1, Hf, Wf)

        # Upsample distance map back to original liquid ROI resolution
        dist_up = F.interpolate(dist, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        anomaly_map = dist_up.squeeze().numpy().astype(np.float32)

        # Smooth heatmap with Gaussian filter
        if gaussian_sigma > 0:
            anomaly_map = cv2.GaussianBlur(anomaly_map, (0, 0), sigmaX=gaussian_sigma, sigmaY=gaussian_sigma)

        anomaly_score = float(np.max(anomaly_map))
        return anomaly_score, anomaly_map

    def save_stats(self, save_path: Path):
        """Save fitted mean and inverse covariance to disk."""
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "mean": self.mean,
                "inv_cov": self.inv_cov,
                "feature_shape": self.feature_shape,
                "idx": self.idx,
                "d_dim": self.d_dim,
                "threshold": self.threshold,
            },
            save_path,
        )
        print(f"-> [Saved PaDiM Stats] Successfully saved to: {save_path}")

    def load_stats(self, load_path: Path):
        """Load fitted stats from disk."""
        load_path = Path(load_path)
        if not load_path.exists():
            raise FileNotFoundError(f"Cannot find file: {load_path}")
        ckpt = torch.load(load_path, map_location="cpu")
        self.mean = ckpt["mean"]
        self.inv_cov = ckpt["inv_cov"]
        self.feature_shape = ckpt.get("feature_shape")
        self.idx = ckpt["idx"]
        self.d_dim = ckpt["d_dim"]
        self.threshold = ckpt.get("threshold", 15.0)
        print(f"-> [Loaded PaDiM Stats] Successfully loaded from: {load_path}")
