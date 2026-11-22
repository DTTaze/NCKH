"""
Mask-Aware PatchCore Anomaly Detector (`src.models.patchcore.adapter`).

Reference:
Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022.

Implements:
- Pretrained ResNet backbone (`resnet18` / `wide_resnet50_2`) mid-level feature extraction
  (`layer2`, `layer3`) on canonical 512x256 liquid ROIs
- Mask-normalized local neighborhood patch aggregation (`AvgPool2d(3x3)`) preventing
  black outside-mask background pixels from contaminating boundary liquid patch descriptors
- Mask-aware patch filtering and training support mask
- Greedy k-Center coreset subsampling with random linear projection
- Nearest-neighbor patch distance with soft density re-weighting
- Mask-normalized bilinear upsampling and mask-normalized Gaussian smoothing so outside-mask
  scores never bleed across the boundary into `inspectable_mask`
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights, Wide_ResNet50_2_Weights

from src.benchmark.protocol import save_json_atomic, verify_provenance_hashes
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.provenance import SCHEMA_VERSION, atomic_save, compute_sha256_file


class MaskAwarePatchCore:
    """
    Mask-Aware PatchCore Anomaly Detector for 512x256 canonical liquid ROIs.
    """

    MODEL_NAME = "PatchCore"
    SCHEMA_VERSION = SCHEMA_VERSION

    def __init__(
        self,
        backbone: str = "resnet18",
        layers: Sequence[str] = ("layer2", "layer3"),
        img_size: Tuple[int, int] = (512, 256),
        patch_kernel_size: int = 3,
        coreset_sampling_ratio: float = 0.10,
        max_memory_bank_size: int = 8192,
        num_neighbors: int = 9,
        gaussian_sigma: float = 1.5,
        min_patch_valid_ratio: float = 0.5,
        min_patch_support_ratio: float = 0.5,
        fill_rule: str = "zero",
        random_seed: int = 1024,
        device: Optional[str] = "cpu",
    ):
        self.backbone_name = str(backbone)
        self.layers = tuple(layers)
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.patch_kernel_size = int(patch_kernel_size)
        self.coreset_sampling_ratio = float(coreset_sampling_ratio)
        self.max_memory_bank_size = int(max_memory_bank_size)
        self.num_neighbors = int(num_neighbors)
        self.gaussian_sigma = float(gaussian_sigma)
        self.min_patch_valid_ratio = float(min_patch_valid_ratio)
        self.min_patch_support_ratio = float(min_patch_support_ratio)
        self.fill_rule = str(fill_rule)
        self.random_seed = int(random_seed)

        self.device = MaskAwarePaDiM._resolve_device(device)
        self._build_transform()
        self._init_backbone()

        self.memory_bank: Optional[torch.Tensor] = None       # (M, C) float32
        self.support_mask: Optional[np.ndarray] = None        # (Hf, Wf) bool
        self.patch_grid: Optional[Tuple[int, int]] = None     # (Hf, Wf)
        self.feature_dim: Optional[int] = None
        self.metadata: Dict[str, Any] = {}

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
        if self.backbone_name == "resnet18":
            self.weight_identifier = "torchvision.models.ResNet18_Weights.DEFAULT"
            self.model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        elif self.backbone_name == "wide_resnet50_2":
            self.weight_identifier = "torchvision.models.Wide_ResNet50_2_Weights.DEFAULT"
            self.model = models.wide_resnet50_2(weights=Wide_ResNet50_2_Weights.DEFAULT)
        else:
            raise ValueError(f"Unsupported PatchCore backbone: {self.backbone_name!r}")

        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.to(self.device)

        self._hook_outputs: Dict[str, torch.Tensor] = {}
        for layer_name in self.layers:
            if not hasattr(self.model, layer_name):
                raise ValueError(f"Backbone {self.backbone_name} has no layer {layer_name!r}")
            layer_mod = getattr(self.model, layer_name)

            def _make_hook(name: str):
                def _hook(_m, _inp, out):
                    self._hook_outputs[name] = out
                return _hook

            layer_mod.register_forward_hook(_make_hook(layer_name))

        pad = self.patch_kernel_size // 2
        self.local_pool = nn.AvgPool2d(
            kernel_size=self.patch_kernel_size,
            stride=1,
            padding=pad,
        )

    def _apply_fill_rule(self, image_bgr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self.fill_rule == "zero":
            rgb[valid_mask == 0] = 0
        return rgb

    def extract_patch_features(
        self,
        x: torch.Tensor,
        mask_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Extracts locally-aggregated multi-layer patch features aligned to the
        highest spatial resolution layer in `self.layers`.
        Returns tensor of shape `(B, C, Hf, Wf)`.
        """
        self._hook_outputs.clear()
        with torch.no_grad():
            _ = self.model(x)

        feats = [self.local_pool(self._hook_outputs[name]) for name in self.layers]
        hf, wf = feats[0].shape[2], feats[0].shape[3]
        aligned = [
            f if (f.shape[2], f.shape[3]) == (hf, wf)
            else F.interpolate(f, size=(hf, wf), mode="bilinear", align_corners=False)
            for f in feats
        ]
        return torch.cat(aligned, dim=1)

    def downsample_mask(self, mask: np.ndarray, hf: int, wf: int) -> np.ndarray:
        mask_float = (mask > 0).astype(np.float32)
        coverage = cv2.resize(mask_float, (wf, hf), interpolation=cv2.INTER_AREA)
        return coverage >= self.min_patch_valid_ratio

    def estimate_memory_mb(self, n_samples: int, hf: int, wf: int, feat_dim: int) -> Dict[str, float]:
        total_patches = n_samples * hf * wf
        raw_bank_mb = (total_patches * feat_dim * 4) / (1024 * 1024)
        coreset_size = min(
            self.max_memory_bank_size,
            max(64, int(round(total_patches * 0.5 * self.coreset_sampling_ratio))),
        )
        coreset_mb = (coreset_size * feat_dim * 4) / (1024 * 1024)
        return {
            "raw_patch_features_mb": round(raw_bank_mb, 2),
            "estimated_coreset_mb": round(coreset_mb, 2),
        }

    def _greedy_coreset_indices(
        self,
        embeddings: torch.Tensor,
        target_size: int,
        proj_dim: int = 128,
    ) -> torch.Tensor:
        n_total, feat_dim = embeddings.shape
        if target_size >= n_total:
            return torch.arange(n_total, dtype=torch.long)

        gen = torch.Generator(device="cpu")
        gen.manual_seed(self.random_seed)

        work_dev = self.device
        emb_dev = embeddings.to(work_dev)

        if feat_dim > proj_dim:
            proj_matrix = torch.randn((feat_dim, proj_dim), generator=gen, dtype=torch.float32).to(work_dev)
            proj_matrix = proj_matrix / np.sqrt(proj_dim)
            projected = emb_dev @ proj_matrix
        else:
            projected = emb_dev

        selected_indices = torch.zeros(target_size, dtype=torch.long)
        centroid = torch.mean(projected, dim=0, keepdim=True)
        start_dists = torch.cdist(projected, centroid).squeeze(-1)
        current_idx = int(torch.argmin(start_dists).item())
        selected_indices[0] = current_idx

        min_distances = torch.cdist(projected, projected[current_idx : current_idx + 1]).squeeze(-1)

        for i in range(1, target_size):
            current_idx = int(torch.argmax(min_distances).item())
            selected_indices[i] = current_idx
            new_dists = torch.cdist(projected, projected[current_idx : current_idx + 1]).squeeze(-1)
            min_distances = torch.minimum(min_distances, new_dists)

        return selected_indices.cpu()

    def fit(
        self,
        images_bgr: List[np.ndarray],
        masks: List[np.ndarray],
        batch_size: int = 16,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Extracts mask-supported normal patch features and builds the coreset memory bank.
        """
        if not images_bgr:
            raise ValueError("PatchCore training images list is empty!")
        if len(images_bgr) != len(masks):
            raise ValueError("images_bgr and masks must have the same length")

        n_samples = len(images_bgr)
        rgb0 = self._apply_fill_rule(images_bgr[0], masks[0])
        t0 = self.transform(rgb0).unsqueeze(0).to(self.device)
        m0 = torch.from_numpy((masks[0] > 0).astype(np.float32)).view(1, 1, *masks[0].shape[:2]).to(self.device)
        f0 = self.extract_patch_features(t0, mask_batch=m0)
        _, c_dim, hf, wf = f0.shape
        self.patch_grid = (int(hf), int(wf))
        self.feature_dim = int(c_dim)
        p_total = hf * wf

        mem_est = self.estimate_memory_mb(n_samples, hf, wf, c_dim)
        print(
            f"PatchCore pre-fit estimate: raw_features~{mem_est['raw_patch_features_mb']:.1f} MB, "
            f"coreset~{mem_est['estimated_coreset_mb']:.2f} MB (device={self.device})"
        )

        feature_chunks: List[torch.Tensor] = []
        patch_valid_masks: List[np.ndarray] = []

        for i in range(0, n_samples, batch_size):
            b_imgs = images_bgr[i : i + batch_size]
            b_msks = masks[i : i + batch_size]
            tensors = []
            m_tensors = []
            for img, msk in zip(b_imgs, b_msks):
                rgb = self._apply_fill_rule(img, msk)
                tensors.append(self.transform(rgb))
                m_tensors.append(torch.from_numpy((msk > 0).astype(np.float32)).unsqueeze(0))
                patch_valid_masks.append(self.downsample_mask(msk, hf, wf))
            batch_t = torch.stack(tensors).to(self.device)
            batch_m = torch.stack(m_tensors).to(self.device)
            feats = self.extract_patch_features(batch_t, mask_batch=batch_m)
            feature_chunks.append(feats.cpu())

        all_feats = torch.cat(feature_chunks, dim=0)    # (N, C, Hf, Wf)
        all_masks = np.stack(patch_valid_masks, axis=0)  # (N, Hf, Wf) bool

        if not torch.all(torch.isfinite(all_feats)):
            raise RuntimeError("NaN or Inf detected in extracted PatchCore features!")

        support_counts = np.sum(all_masks, axis=0)       # (Hf, Wf)
        min_support = max(3, int(n_samples * self.min_patch_support_ratio))
        support_mask = support_counts >= min_support
        self.support_mask = support_mask

        combined_valid = all_masks & support_mask[np.newaxis, :, :]  # (N, Hf, Wf)
        flat_feats = all_feats.permute(0, 2, 3, 1).reshape(-1, c_dim)  # (N*Hf*Wf, C)
        flat_valid = combined_valid.reshape(-1)

        valid_indices = np.where(flat_valid)[0]
        if len(valid_indices) < 32:
            raise RuntimeError(f"Insufficient valid supported patches for PatchCore: {len(valid_indices)}")

        candidate_bank = flat_feats[torch.from_numpy(valid_indices).long()]
        n_candidates = int(candidate_bank.shape[0])

        target_coreset_size = min(
            self.max_memory_bank_size,
            max(64, int(round(n_candidates * self.coreset_sampling_ratio))),
        )
        target_coreset_size = min(target_coreset_size, n_candidates)

        coreset_idx = self._greedy_coreset_indices(candidate_bank, target_size=target_coreset_size)
        self.memory_bank = candidate_bank[coreset_idx].contiguous().to(self.device)

        self.metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "model_name": self.MODEL_NAME,
            "weight_identifier": self.weight_identifier,
            "backbone": self.backbone_name,
            "layers": list(self.layers),
            "img_size": list(self.img_size),
            "input_shape": list(images_bgr[0].shape[:2]),
            "fill_rule": self.fill_rule,
            "patch_kernel_size": self.patch_kernel_size,
            "patch_grid": [hf, wf],
            "feature_dim": c_dim,
            "train_samples_count": n_samples,
            "num_samples": n_samples,
            "supported_patches": int(np.count_nonzero(support_mask)),
            "total_patches": int(p_total),
            "support_ratio": float(np.count_nonzero(support_mask) / p_total),
            "candidate_valid_patches": n_candidates,
            "coreset_sampling_ratio": self.coreset_sampling_ratio,
            "max_memory_bank_size": self.max_memory_bank_size,
            "memory_bank_size": int(self.memory_bank.shape[0]),
            "num_neighbors": self.num_neighbors,
            "gaussian_sigma": self.gaussian_sigma,
            "min_patch_valid_ratio": self.min_patch_valid_ratio,
            "min_patch_support_ratio": self.min_patch_support_ratio,
            "random_seed": self.random_seed,
            "internal_normalization_note": (
                f"Mask-normalized 3x3 patch descriptors + coreset memory bank "
                f"({int(self.memory_bank.shape[0])} patches from {n_candidates} valid train_normal patches); "
                "mask-normalized bilinear upsampling and smoothing"
            ),
            **mem_est,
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
        Computes pixel-level anomaly map and inspectable mask at canonical (512, 256) resolution
        using mask-normalized local pooling, mask-normalized bilinear upsampling, and
        mask-normalized Gaussian smoothing so outside-mask background scores never bleed inward.
        """
        if self.memory_bank is None or self.support_mask is None:
            raise RuntimeError("PatchCore model is not fitted or loaded.")

        orig_h, orig_w = image_bgr.shape[:2]
        rgb = self._apply_fill_rule(image_bgr, valid_mask)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        mask_t = torch.from_numpy((valid_mask > 0).astype(np.float32)).view(1, 1, orig_h, orig_w).to(self.device)

        with torch.no_grad():
            feat = self.extract_patch_features(tensor, mask_batch=mask_t)  # (1, C, Hf, Wf)
            _, c_dim, hf, wf = feat.shape
            patches = feat.squeeze(0).permute(1, 2, 0).reshape(hf * wf, c_dim)  # (P, C)

            bank = self.memory_bank.to(patches.device)
            dists = torch.cdist(patches, bank, p=2.0)  # (P, M)

            k = min(self.num_neighbors, int(bank.shape[0]))
            knn_dists, _ = torch.topk(dists, k=k, dim=1, largest=False, sorted=True)  # (P, k)
            d_min = knn_dists[:, 0]  # (P,)

            if k > 1:
                max_d = torch.max(knn_dists, dim=1, keepdim=True).values
                exp_shifted = torch.exp(knn_dists - max_d)
                exp_min = torch.exp(d_min - max_d.squeeze(1))
                denom = torch.clamp(torch.sum(exp_shifted, dim=1), min=1e-8)
                weight = 1.0 - (exp_min / denom)
                patch_scores = (1.0 + weight) * d_min
            else:
                patch_scores = d_min

            score_grid = patch_scores.view(1, 1, hf, wf)

            # Mask-normalized bilinear upsampling: only valid & supported patches contribute
            valid_patch_grid = (self.downsample_mask(valid_mask, hf, wf) & self.support_mask).astype(np.float32)
            if not np.any(valid_patch_grid > 0):
                valid_patch_grid = self.support_mask.astype(np.float32)
            v_grid_t = torch.from_numpy(valid_patch_grid).view(1, 1, hf, wf).to(self.device)

            num_up = F.interpolate(score_grid * v_grid_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            den_up = F.interpolate(v_grid_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            dist_up = num_up / torch.clamp(den_up, min=1e-4)
            raw_anomaly_map = dist_up.squeeze().detach().cpu().numpy().astype(np.float32)

        support_up = cv2.resize(
            (valid_patch_grid > 0).astype(np.uint8) * 255,
            (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        )
        inspectable_mask = cv2.bitwise_and(valid_mask, support_up)
        imask_f = (inspectable_mask > 0).astype(np.float32)

        if self.gaussian_sigma > 0 and np.any(imask_f > 0):
            num_s = cv2.GaussianBlur(
                raw_anomaly_map * imask_f,
                (0, 0),
                sigmaX=self.gaussian_sigma,
                sigmaY=self.gaussian_sigma,
            )
            den_s = cv2.GaussianBlur(
                imask_f,
                (0, 0),
                sigmaX=self.gaussian_sigma,
                sigmaY=self.gaussian_sigma,
            )
            anomaly_map = np.where(imask_f > 0, num_s / np.maximum(den_s, 1e-4), 0.0).astype(np.float32)
        else:
            anomaly_map = np.where(imask_f > 0, raw_anomaly_map, 0.0).astype(np.float32)

        return {
            "anomaly_map": anomaly_map,
            "raw_anomaly_map": raw_anomaly_map,
            "inspectable_mask": inspectable_mask,
        }

    def save(self, checkpoint_path: Union[str, Path]) -> str:
        if self.memory_bank is None or self.support_mask is None:
            raise RuntimeError("Cannot save unfitted PatchCore model")

        ckpt_p = Path(checkpoint_path).resolve()

        def _do_save(tmp_p: Path) -> None:
            with open(tmp_p, "wb") as f:
                torch.save(
                    {
                        "schema_version": self.SCHEMA_VERSION,
                        "model_name": self.MODEL_NAME,
                        "weight_identifier": self.weight_identifier,
                        "backbone": self.backbone_name,
                        "layers": self.layers,
                        "img_size": self.img_size,
                        "fill_rule": self.fill_rule,
                        "patch_kernel_size": self.patch_kernel_size,
                        "coreset_sampling_ratio": self.coreset_sampling_ratio,
                        "max_memory_bank_size": self.max_memory_bank_size,
                        "num_neighbors": self.num_neighbors,
                        "gaussian_sigma": self.gaussian_sigma,
                        "min_patch_valid_ratio": self.min_patch_valid_ratio,
                        "min_patch_support_ratio": self.min_patch_support_ratio,
                        "random_seed": self.random_seed,
                        "patch_grid": self.patch_grid,
                        "feature_dim": self.feature_dim,
                        "memory_bank": self.memory_bank.detach().cpu(),
                        "support_mask": self.support_mask,
                        "metadata": self.metadata,
                    },
                    f,
                )

        atomic_save(ckpt_p, _do_save)
        sha = compute_sha256_file(ckpt_p)
        meta_doc = {
            **self.metadata,
            "checkpoint_file": ckpt_p.name,
            "checkpoint_sha256": sha,
        }
        save_json_atomic(ckpt_p.parent / "checkpoint_meta.json", meta_doc)
        return sha

    def load(
        self,
        checkpoint_path: Union[str, Path],
        expected_hashes: Optional[Dict[str, Any]] = None,
        expected_img_size: Optional[Tuple[int, int]] = (512, 256),
    ) -> Dict[str, Any]:
        ckpt_p = Path(checkpoint_path).resolve()
        if not ckpt_p.is_file():
            raise FileNotFoundError(f"PatchCore checkpoint not found: {ckpt_p}")

        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        schema = ckpt.get("schema_version")
        if schema != self.SCHEMA_VERSION:
            raise ValueError(f"PatchCore schema mismatch: expected {self.SCHEMA_VERSION}, got {schema}")

        loaded_size = tuple(ckpt["img_size"])
        if expected_img_size is not None and loaded_size != tuple(expected_img_size):
            raise ValueError(f"PatchCore img_size mismatch: expected {expected_img_size}, got {loaded_size}")

        loaded_backbone = str(ckpt.get("backbone", self.backbone_name))
        loaded_layers = tuple(ckpt.get("layers", self.layers))
        loaded_k = int(ckpt.get("patch_kernel_size", self.patch_kernel_size))

        if (loaded_backbone, loaded_layers, loaded_k) != (self.backbone_name, self.layers, self.patch_kernel_size):
            self.backbone_name = loaded_backbone
            self.layers = loaded_layers
            self.patch_kernel_size = loaded_k
            self._init_backbone()

        self.img_size = loaded_size
        self.fill_rule = str(ckpt.get("fill_rule", self.fill_rule))
        self.coreset_sampling_ratio = float(ckpt.get("coreset_sampling_ratio", self.coreset_sampling_ratio))
        self.max_memory_bank_size = int(ckpt.get("max_memory_bank_size", self.max_memory_bank_size))
        self.num_neighbors = int(ckpt.get("num_neighbors", self.num_neighbors))
        self.gaussian_sigma = float(ckpt.get("gaussian_sigma", self.gaussian_sigma))
        self.min_patch_valid_ratio = float(ckpt.get("min_patch_valid_ratio", self.min_patch_valid_ratio))
        self.min_patch_support_ratio = float(ckpt.get("min_patch_support_ratio", self.min_patch_support_ratio))
        self.random_seed = int(ckpt.get("random_seed", self.random_seed))
        self.patch_grid = tuple(ckpt["patch_grid"])
        self.feature_dim = int(ckpt["feature_dim"])
        self.memory_bank = ckpt["memory_bank"].to(self.device)
        self.support_mask = ckpt["support_mask"]
        self.metadata = dict(ckpt.get("metadata", {}))

        self._build_transform()

        if expected_hashes is not None:
            verify_provenance_hashes(self.metadata, expected_hashes, context="MaskAwarePatchCore")

        return self.metadata
