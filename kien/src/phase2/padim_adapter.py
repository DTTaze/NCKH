"""
Phase 2 Modernized PaDiM Adapter.

Implements Milestone E & P1 requirements:
- ResNet18 backbone, layers 1-3 concatenation and fixed dimension reduction
- Preserves 2:1 aspect ratio: img_size=(512, 256) [H, W]
- Consistent fill rule for pixels outside valid mask (applied identically in fit & predict)
- Returns both raw_anomaly_map and inspectable-masked anomaly_map
- RAM estimation and chunked statistics calculation
- Strict checkpoint validation with schema, shape, indices, and hash checking
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from .provenance import (
    PRETRAINED_WEIGHT_IDENTIFIER,
    SCHEMA_VERSION,
    atomic_save,
    verify_fingerprint,
)


class MaskAwarePaDiM:
    """
    Mask-Aware PaDiM Anomaly Detector using ResNet18 backbone.
    """

    SCHEMA_VERSION = SCHEMA_VERSION
    WEIGHT_IDENTIFIER = PRETRAINED_WEIGHT_IDENTIFIER

    def __init__(
        self,
        d_dim: int = 100,
        img_size: Tuple[int, int] = (512, 256),    # (H, W)
        device: Optional[str] = "cpu",
        random_seed: int = 1024,
        epsilon: float = 0.01,
        gaussian_sigma: float = 0.0,
        min_patch_valid_ratio: float = 0.5,
        min_patch_support_ratio: float = 0.5,
        fill_rule: str = "zero",                   # "zero" (black out invalid background)
    ):
        self.d_dim = d_dim
        self.img_size = tuple(img_size)            # (H, W)
        self.random_seed = random_seed
        self.epsilon = float(epsilon)
        self.gaussian_sigma = float(gaussian_sigma)
        self.min_patch_valid_ratio = float(min_patch_valid_ratio)
        self.min_patch_support_ratio = float(min_patch_support_ratio)
        self.fill_rule = fill_rule

        # An explicit CUDA request must never silently run on CPU.
        self.device = self._resolve_device(device)
        self._build_transform()
        self._init_backbone()

        # Distribution parameters
        self.mean: Optional[torch.Tensor] = None        # (D, Hf, Wf)
        self.inv_cov: Optional[torch.Tensor] = None    # (Hf * Wf, D, D)
        self.support_mask: Optional[np.ndarray] = None # (Hf, Wf) bool
        self.patch_grid: Optional[Tuple[int, int]] = None
        self.metadata: Dict[str, Any] = {}

    @staticmethod
    def _resolve_device(requested: Optional[str]) -> torch.device:
        if requested in (None, "cpu"):
            return torch.device("cpu")
        if requested != "cuda":
            raise ValueError(f"Unsupported PaDiM device: {requested!r}; use cpu or cuda")
        if not torch.cuda.is_available():
            raise RuntimeError("PaDiM requested CUDA, but torch.cuda.is_available() is False")
        major, minor = torch.cuda.get_device_capability()
        capability = f"{major}{minor}"
        architectures = torch.cuda.get_arch_list()
        # CUDA cubins for an earlier minor revision of the same major version
        # can run on this GPU (for example, sm_86 on sm_89).
        compatible_cubin = any(f"sm_{major}{supported_minor}" in architectures for supported_minor in range(minor + 1))
        if not compatible_cubin and f"compute_{capability}" not in architectures:
            raise RuntimeError(
                f"PaDiM requested CUDA GPU {torch.cuda.get_device_name(0)} (sm_{capability}), "
                f"but PyTorch {torch.__version__} supports {architectures}. "
                "Install a PyTorch CUDA build that supports this GPU."
            )
        try:
            torch.empty(1, device="cuda").add_(1)
        except RuntimeError as exc:
            raise RuntimeError("PaDiM CUDA initialization failed; check the PyTorch build and driver") from exc
        return torch.device("cuda")

    def _build_transform(self) -> None:
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def _init_backbone(self) -> None:
        self.model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.to(self.device)

        self.features: List[torch.Tensor] = []

        def hook(m, inp, out):
            self.features.append(out)

        self.model.layer1[-1].register_forward_hook(hook)
        self.model.layer2[-1].register_forward_hook(hook)
        self.model.layer3[-1].register_forward_hook(hook)

        # ResNet18: layer1 (64) + layer2 (128) + layer3 (256) = 448
        total_channels = 64 + 128 + 256
        torch.manual_seed(self.random_seed)
        self.idx = torch.randperm(total_channels)[: self.d_dim]

    def _apply_fill_rule(self, image_bgr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        """Applies consistent fill rule for pixels outside valid mask."""
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self.fill_rule == "zero":
            outside = (valid_mask == 0)
            rgb[outside] = 0
        return rgb

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        self.features.clear()
        with torch.no_grad():
            _ = self.model(x)

        f1, f2, f3 = self.features
        hf, wf = f1.shape[2], f1.shape[3]
        f2 = F.interpolate(f2, size=(hf, wf), mode="bilinear", align_corners=False)
        f3 = F.interpolate(f3, size=(hf, wf), mode="bilinear", align_corners=False)

        cat = torch.cat([f1, f2, f3], dim=1)
        idx_dev = self.idx.to(cat.device)
        return torch.index_select(cat, 1, idx_dev)

    def downsample_mask(self, mask: np.ndarray, hf: int, wf: int) -> np.ndarray:
        mask_float = (mask > 0).astype(np.float32)
        patch_coverage = cv2.resize(mask_float, (wf, hf), interpolation=cv2.INTER_AREA)
        return patch_coverage >= self.min_patch_valid_ratio

    def estimate_ram_mb(self, n_samples: int, hf: int, wf: int) -> float:
        """Estimates peak RAM requirement in MB for fitting."""
        feature_bytes = n_samples * self.d_dim * hf * wf * 4
        cov_bytes = hf * wf * self.d_dim * self.d_dim * 4 * 2
        return (feature_bytes + cov_bytes) / (1024 * 1024)

    def fit(
        self,
        images_bgr: List[np.ndarray],
        masks: List[np.ndarray],
        batch_size: int = 16,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fit Gaussian distributions on patch features from normal training samples.
        """
        if not images_bgr:
            raise ValueError("Training images list is empty!")

        n_samples = len(images_bgr)
        feature_chunks: List[torch.Tensor] = []
        patch_valid_masks: List[np.ndarray] = []

        # Determine feature grid shape from first sample
        rgb_0 = self._apply_fill_rule(images_bgr[0], masks[0])
        sample_tensor = self.transform(rgb_0).unsqueeze(0).to(self.device)
        sample_feat = self.extract_features(sample_tensor)
        hf, wf = sample_feat.shape[2], sample_feat.shape[3]
        self.patch_grid = (hf, wf)
        p_total = hf * wf

        est_ram = self.estimate_ram_mb(n_samples, hf, wf)
        print(f"PaDiM pre-fit RAM estimate: ~{est_ram:.1f} MB "
              f"(feature extraction: {self.device}; covariance fitting: cpu)")

        for i in range(0, n_samples, batch_size):
            b_imgs = images_bgr[i : i + batch_size]
            b_msks = masks[i : i + batch_size]
            tensors = []
            for img, msk in zip(b_imgs, b_msks):
                rgb = self._apply_fill_rule(img, msk)
                tensors.append(self.transform(rgb))
                patch_valid_masks.append(self.downsample_mask(msk, hf, wf))
            batch_t = torch.stack(tensors).to(self.device)
            feats = self.extract_features(batch_t)
            feature_chunks.append(feats.cpu())

        all_feats = torch.cat(feature_chunks, dim=0)  # (N, D, Hf, Wf)
        all_masks = np.stack(patch_valid_masks, axis=0) # (N, Hf, Wf) bool

        # Verify finite numbers
        if not torch.all(torch.isfinite(all_feats)):
            raise RuntimeError("NaN or Inf detected in extracted PaDiM features!")

        # Calculate patch support across training samples
        support_counts = np.sum(all_masks, axis=0)     # (Hf, Wf)
        min_support = max(3, int(n_samples * self.min_patch_support_ratio))
        support_mask = support_counts >= min_support
        self.support_mask = support_mask

        d = self.d_dim
        mean_tensor = torch.zeros((d, hf, wf), dtype=torch.float32)
        inv_cov_tensor = torch.zeros((p_total, d, d), dtype=torch.float32)
        reg_eye = torch.eye(d, dtype=torch.float32) * self.epsilon

        flat_masks = all_masks.reshape(n_samples, p_total) # (N, P)
        flat_feats = all_feats.permute(2, 3, 0, 1).reshape(p_total, n_samples, d) # (P, N, D)

        unsupported_count = 0
        for p in range(p_total):
            py, px = divmod(p, wf)
            if not support_mask[py, px]:
                unsupported_count += 1
                inv_cov_tensor[p] = torch.eye(d)
                continue

            valid_idx = np.where(flat_masks[:, p])[0]
            n_valid = len(valid_idx)
            if n_valid < 2:
                unsupported_count += 1
                inv_cov_tensor[p] = torch.eye(d)
                continue

            p_samples = flat_feats[p, valid_idx, :] # (N_valid, D)
            m = torch.mean(p_samples, dim=0)         # (D,)
            mean_tensor[:, py, px] = m

            diff = p_samples - m.unsqueeze(0)        # (N_valid, D)
            cov = (diff.T @ diff) / max(1, n_valid - 1) # (D, D)
            cov_reg = cov + reg_eye

            inv_c = torch.linalg.pinv(cov_reg)
            inv_cov_tensor[p] = inv_c

        self.mean = mean_tensor
        self.inv_cov = inv_cov_tensor

        self.metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "weight_identifier": self.WEIGHT_IDENTIFIER,
            "backbone": "resnet18",
            "img_size": list(self.img_size),
            "input_shape": list(images_bgr[0].shape[:2]),
            "d_dim": self.d_dim,
            "fill_rule": self.fill_rule,
            "patch_grid": [hf, wf],
            "num_samples": n_samples,
            "supported_patches": int(np.count_nonzero(support_mask)),
            "unsupported_patches": unsupported_count,
            "total_patches": p_total,
            "support_ratio": float(np.count_nonzero(support_mask) / p_total),
            "epsilon": self.epsilon,
            "gaussian_sigma": self.gaussian_sigma,
            "random_seed": self.random_seed,
        }
        if metadata:
            self.metadata.update(metadata)

        return self.metadata

    def predict(
        self,
        image_bgr: np.ndarray,
        valid_mask: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Compute anomaly score and heatmaps.
        Returns both raw_anomaly_map and inspectable-masked anomaly_map.
        """
        if self.mean is None or self.inv_cov is None:
            raise RuntimeError("PaDiM model is not fitted or loaded.")

        if self.metadata.get('roi_schema_version') == 'source-roi-v1' and image_bgr.shape[:2] != tuple(self.img_size):
            raise ValueError('Metadata ROI input resolution differs from PaDiM checkpoint; reconstruct at fitted size')
        orig_h, orig_w = image_bgr.shape[:2]
        rgb = self._apply_fill_rule(image_bgr, valid_mask)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)

        feat = self.extract_features(tensor).cpu() # (1, D, Hf, Wf)
        _, d, hf, wf = feat.shape
        p_total = hf * wf

        feat_flat = feat.squeeze(0).permute(1, 2, 0).reshape(p_total, d) # (P, D)
        mean_flat = self.mean.permute(1, 2, 0).reshape(p_total, d)        # (P, D)
        diff = feat_flat - mean_flat                                      # (P, D)

        dist_sq = torch.bmm(diff.unsqueeze(1), torch.bmm(self.inv_cov, diff.unsqueeze(-1))).squeeze() # (P,)
        dist = torch.sqrt(torch.clamp(dist_sq, min=0.0)).view(1, 1, hf, wf)

        # Upsample distance map back to original canonical ROI resolution (H, W)
        dist_up = F.interpolate(dist, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        raw_anomaly_map = dist_up.squeeze().numpy().astype(np.float32)

        # Gaussian smoothing if configured
        if self.gaussian_sigma > 0:
            smoothed_map = cv2.GaussianBlur(
                raw_anomaly_map, (0, 0),
                sigmaX=self.gaussian_sigma,
                sigmaY=self.gaussian_sigma,
            )
        else:
            smoothed_map = raw_anomaly_map.copy()

        # Feature support upsampling to pixel grid
        support_up = cv2.resize(
            self.support_mask.astype(np.uint8) * 255,
            (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        )
        inspectable_mask = cv2.bitwise_and(valid_mask, support_up)

        # Masked anomaly map (zero outside inspectable region)
        anomaly_map = smoothed_map.copy()
        anomaly_map[inspectable_mask == 0] = 0.0

        return {
            "anomaly_map": anomaly_map,
            "raw_anomaly_map": raw_anomaly_map,
            "inspectable_mask": inspectable_mask,
        }

    def save(self, file_path: Union[str, Path]) -> None:
        file_path = Path(file_path)

        def _do_save(tmp_p: Path) -> None:
            with open(tmp_p, "wb") as f:
                torch.save(
                    {
                        "schema_version": self.SCHEMA_VERSION,
                        "weight_identifier": self.WEIGHT_IDENTIFIER,
                        "mean": self.mean,
                        "inv_cov": self.inv_cov,
                        "support_mask": self.support_mask,
                        "patch_grid": self.patch_grid,
                        "idx": self.idx,
                        "d_dim": self.d_dim,
                        "img_size": self.img_size,
                        "fill_rule": self.fill_rule,
                        "random_seed": self.random_seed,
                        "epsilon": self.epsilon,
                        "gaussian_sigma": self.gaussian_sigma,
                        "metadata": self.metadata,
                    },
                    f,
                )

        atomic_save(file_path, _do_save)

    def load(
        self,
        file_path: Union[str, Path],
        expected_hashes: Optional[Dict[str, Any]] = None,
        expected_img_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"PaDiM checkpoint not found: {file_path}")

        ckpt = torch.load(file_path, map_location="cpu", weights_only=False)
        schema = ckpt.get("schema_version")
        if schema != self.SCHEMA_VERSION:
            raise ValueError(f"Schema mismatch: expected {self.SCHEMA_VERSION}, got {schema}")

        loaded_img_size = tuple(ckpt["img_size"])
        if expected_img_size and loaded_img_size != tuple(expected_img_size):
            raise ValueError(
                f"PaDiM checkpoint img_size mismatch: expected {expected_img_size}, got {loaded_img_size}"
            )

        self.mean = ckpt["mean"]
        self.inv_cov = ckpt["inv_cov"]
        self.support_mask = ckpt["support_mask"]
        self.patch_grid = tuple(ckpt["patch_grid"])
        self.idx = ckpt["idx"]
        self.d_dim = ckpt["d_dim"]
        self.img_size = loaded_img_size
        self.fill_rule = ckpt.get("fill_rule", self.fill_rule)
        self.epsilon = ckpt.get("epsilon", self.epsilon)
        self.gaussian_sigma = ckpt.get("gaussian_sigma", self.gaussian_sigma)
        self.metadata = ckpt.get("metadata", {})

        # Reconstruct transform with exact loaded img_size
        self._build_transform()

        if expected_hashes:
            verify_fingerprint(self.metadata, expected_hashes, context="MaskAwarePaDiM")
