"""
Mask-Aware EfficientAD Anomaly Detector (`src.models.efficientad.adapter`).

Reference:
Batzner et al., "EfficientAD: Accurate Visual Anomaly Detection at
Millisecond-Level Latencies", WACV 2024.

Implements:
- Frozen pretrained Teacher feature extractor + channel-wise mean/std normalization
  computed strictly on `train_normal` fit subset
- Local Patch Description Network (PDN) Student with dual heads (`S_st` and `S_ae`)
  and online hard-mining loss + synthetic patch perturbation regularization
- Global convolutional Autoencoder branch capturing bottle-wide liquid consistency
- Internal map quantile normalization (`q_a=0.90, q_b=0.995`) estimated strictly on
  a video-disjoint subset of `train_normal` (never `val_calibration` or `test_*`),
  kept explicitly separate from the `val_calibration` decision threshold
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
from torchvision.models import ResNet18_Weights

from src.benchmark.data import split_train_normal_by_video
from src.benchmark.protocol import save_json_atomic, verify_provenance_hashes
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.provenance import SCHEMA_VERSION, atomic_save, compute_sha256_file


class _PDNStudent(nn.Module):
    """
    Fast local Patch Description Network (PDN) mapping (B, 3, 512, 256)
    to (B, 2 * out_channels, 64, 32) at stride 8.
    """

    def __init__(self, out_channels: int = 192):
        super().__init__()
        self.out_channels = int(out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(256, 2 * self.out_channels, kernel_size=1, stride=1, padding=0),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.net(x)
        s_st = out[:, : self.out_channels, :, :]
        s_ae = out[:, self.out_channels :, :, :]
        return s_st, s_ae


class _GlobalAutoencoder(nn.Module):
    """
    Global convolutional Autoencoder mapping (B, 3, 512, 256) through a compact
    bottleneck to reconstruct teacher feature maps of shape (B, out_channels, 64, 32).
    """

    def __init__(self, out_channels: int = 192, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),       # 256x128
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),      # 128x64
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),     # 64x32
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, 128, kernel_size=4, stride=2, padding=1),    # 32x16
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, latent_dim, kernel_size=4, stride=2, padding=1),  # 16x8
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 32x16
            nn.Conv2d(latent_dim, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),  # 64x32
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(128, out_channels, kernel_size=3, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


class MaskAwareEfficientAD:
    """
    Mask-Aware EfficientAD Detector for canonical 512x256 liquid ROIs.
    """

    MODEL_NAME = "EfficientAD"
    SCHEMA_VERSION = SCHEMA_VERSION

    def __init__(
        self,
        teacher_backbone: str = "resnet18",
        teacher_layers: Sequence[str] = ("layer2", "layer3"),
        img_size: Tuple[int, int] = (512, 256),
        out_channels: int = 192,
        ae_latent_dim: int = 128,
        train_steps: int = 1200,
        batch_size: int = 8,
        learning_rate: float = 0.001,
        weight_decay: float = 1e-5,
        hard_mining_quantile: float = 0.99,
        internal_norm_video_count: int = 3,
        map_norm_q_low: float = 0.90,
        map_norm_q_high: float = 0.995,
        gaussian_sigma: float = 2.0,
        min_patch_valid_ratio: float = 0.5,
        min_patch_support_ratio: float = 0.5,
        fill_rule: str = "zero",
        random_seed: int = 1024,
        device: Optional[str] = "cpu",
    ):
        self.teacher_backbone_name = str(teacher_backbone)
        self.teacher_layers = tuple(teacher_layers)
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.out_channels = int(out_channels)
        self.ae_latent_dim = int(ae_latent_dim)
        self.train_steps = int(train_steps)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.hard_mining_quantile = float(hard_mining_quantile)
        self.internal_norm_video_count = int(internal_norm_video_count)
        self.map_norm_q_low = float(map_norm_q_low)
        self.map_norm_q_high = float(map_norm_q_high)
        self.gaussian_sigma = float(gaussian_sigma)
        self.min_patch_valid_ratio = float(min_patch_valid_ratio)
        self.min_patch_support_ratio = float(min_patch_support_ratio)
        self.fill_rule = str(fill_rule)
        self.random_seed = int(random_seed)

        self.device = MaskAwarePaDiM._resolve_device(device)
        self._build_transform()
        self._init_networks()

        self.teacher_mean: Optional[torch.Tensor] = None      # (1, C, 1, 1)
        self.teacher_std: Optional[torch.Tensor] = None       # (1, C, 1, 1)
        self.support_mask: Optional[np.ndarray] = None        # (Hf, Wf) bool
        self.patch_grid: Tuple[int, int] = (self.img_size[0] // 8, self.img_size[1] // 8)
        self.map_norm_stats: Optional[Dict[str, float]] = None
        self.training_history: List[Dict[str, float]] = []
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

    def _init_networks(self) -> None:
        torch.manual_seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)

        if self.teacher_backbone_name != "resnet18":
            raise ValueError(f"Unsupported EfficientAD teacher backbone: {self.teacher_backbone_name!r}")

        self.weight_identifier = "torchvision.models.ResNet18_Weights.DEFAULT"
        self.teacher_backbone = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        self.teacher_backbone.eval()
        for p in self.teacher_backbone.parameters():
            p.requires_grad = False
        self.teacher_backbone.to(self.device)

        self._teacher_hooks: Dict[str, torch.Tensor] = {}
        for l_name in self.teacher_layers:
            mod = getattr(self.teacher_backbone, l_name)

            def _make_hook(name: str):
                def _hook(_m, _inp, out):
                    self._teacher_hooks[name] = out
                return _hook

            mod.register_forward_hook(_make_hook(l_name))

        # Fixed seeded 1x1 teacher projection from 384 (128+256) to out_channels
        torch.manual_seed(self.random_seed)
        self.teacher_proj = nn.Conv2d(384, self.out_channels, kernel_size=1, stride=1, bias=False)
        nn.init.orthogonal_(self.teacher_proj.weight)
        for p in self.teacher_proj.parameters():
            p.requires_grad = False
        self.teacher_proj.eval().to(self.device)

        self.student = _PDNStudent(out_channels=self.out_channels).to(self.device)
        self.autoencoder = _GlobalAutoencoder(
            out_channels=self.out_channels,
            latent_dim=self.ae_latent_dim,
        ).to(self.device)

    def _apply_fill_rule(self, image_bgr: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self.fill_rule == "zero":
            rgb[valid_mask == 0] = 0
        return rgb

    def downsample_mask(self, mask: np.ndarray, hf: int, wf: int) -> np.ndarray:
        mask_float = (mask > 0).astype(np.float32)
        coverage = cv2.resize(mask_float, (wf, hf), interpolation=cv2.INTER_AREA)
        return coverage >= self.min_patch_valid_ratio

    def _extract_raw_teacher(self, x: torch.Tensor) -> torch.Tensor:
        self._teacher_hooks.clear()
        with torch.no_grad():
            _ = self.teacher_backbone(x)
            f2 = self._teacher_hooks["layer2"]
            f3 = self._teacher_hooks["layer3"]
            hf, wf = f2.shape[2], f2.shape[3]
            f3_up = F.interpolate(f3, size=(hf, wf), mode="bilinear", align_corners=False)
            cat = torch.cat([f2, f3_up], dim=1)
            return self.teacher_proj(cat)

    def _extract_normalized_teacher(self, x: torch.Tensor) -> torch.Tensor:
        if self.teacher_mean is None or self.teacher_std is None:
            raise RuntimeError("Teacher normalization stats are not initialized")
        raw = self._extract_raw_teacher(x)
        return (raw - self.teacher_mean.to(raw.device)) / self.teacher_std.to(raw.device)

    def _compute_raw_branch_maps(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns `(map_st, map_ae)` of shape `(B, 1, Hf, Wf)` before quantile normalization.
        """
        with torch.no_grad():
            t_feat = self._extract_normalized_teacher(x)
            s_st, s_ae = self.student(x)
            ae_out = self.autoencoder(x)
            map_st = torch.mean((t_feat - s_st) ** 2, dim=1, keepdim=True)
            map_ae = torch.mean((ae_out - s_ae) ** 2, dim=1, keepdim=True)
        return map_st, map_ae

    def fit(
        self,
        train_bundle: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fits EfficientAD strictly on `train_normal` samples:
        1. Splits `train_normal` by video group into `fit_subset` (gradient updates & teacher mean/std)
           and `internal_val_subset` (map normalization quantiles `q_a, q_b`).
        2. Computes teacher channel mean/std on valid supported patches of `fit_subset`.
        3. Trains Student and Autoencoder for `self.train_steps` steps.
        4. Estimates internal map normalization quantiles `q_a, q_b` on `internal_val_subset`.
        """
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)

        split_info = split_train_normal_by_video(
            train_bundle,
            holdout_video_count=self.internal_norm_video_count,
            seed=self.random_seed,
        )
        fit_imgs = split_info["fit_images_bgr"]
        fit_msks = split_info["fit_masks"]
        norm_imgs = split_info["internal_val_images_bgr"]
        norm_msks = split_info["internal_val_masks"]

        n_fit = len(fit_imgs)
        hf, wf = self.img_size[0] // 8, self.img_size[1] // 8
        self.patch_grid = (hf, wf)

        # Pre-transform tensors and patch valid masks for fit subset
        fit_tensors_list: List[torch.Tensor] = []
        fit_patch_masks_list: List[np.ndarray] = []
        for img, msk in zip(fit_imgs, fit_msks):
            rgb = self._apply_fill_rule(img, msk)
            fit_tensors_list.append(self.transform(rgb))
            fit_patch_masks_list.append(self.downsample_mask(msk, hf, wf))

        all_fit_tensors = torch.stack(fit_tensors_list)                # (N_fit, 3, H, W)
        all_fit_patch_masks = np.stack(fit_patch_masks_list, axis=0)   # (N_fit, Hf, Wf) bool

        # Compute patch support mask across all train_normal samples
        all_train_masks = [self.downsample_mask(m, hf, wf) for m in train_bundle["masks"]]
        support_counts = np.sum(np.stack(all_train_masks, axis=0), axis=0)
        min_support = max(3, int(len(train_bundle["masks"]) * self.min_patch_support_ratio))
        self.support_mask = support_counts >= min_support

        # 1. Compute Teacher channel mean and std over valid supported patches in fit_subset
        teacher_feats_chunks: List[torch.Tensor] = []
        for i in range(0, n_fit, 16):
            bt = all_fit_tensors[i : i + 16].to(self.device)
            teacher_feats_chunks.append(self._extract_raw_teacher(bt).cpu())
        all_t_raw = torch.cat(teacher_feats_chunks, dim=0)  # (N_fit, C, Hf, Wf)

        valid_fit_grid = torch.from_numpy(
            all_fit_patch_masks & self.support_mask[np.newaxis, :, :]
        )  # (N_fit, Hf, Wf) bool
        # Permute to (N_fit, Hf, Wf, C) and select valid positions
        valid_t_vecs = all_t_raw.permute(0, 2, 3, 1)[valid_fit_grid]  # (N_valid_pos, C)
        t_mean = torch.mean(valid_t_vecs, dim=0).view(1, self.out_channels, 1, 1)
        t_std = torch.clamp(torch.std(valid_t_vecs, dim=0), min=1e-4).view(1, self.out_channels, 1, 1)
        self.teacher_mean = t_mean.to(self.device)
        self.teacher_std = t_std.to(self.device)

        # Precompute normalized teacher targets for fast training steps
        norm_t_targets = ((all_t_raw - t_mean) / t_std).contiguous()  # (N_fit, C, Hf, Wf)
        valid_mask_tensors = valid_fit_grid.unsqueeze(1).float()       # (N_fit, 1, Hf, Wf)

        # 2. Train Student and Autoencoder
        self.student.train()
        self.autoencoder.train()
        optimizer = torch.optim.AdamW(
            list(self.student.parameters()) + list(self.autoencoder.parameters()),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.train_steps,
            eta_min=self.learning_rate * 0.05,
        )

        rng = np.random.default_rng(self.random_seed)
        self.training_history = []

        for step in range(1, self.train_steps + 1):
            batch_idx = rng.integers(0, n_fit, size=min(self.batch_size, n_fit))
            x_b = all_fit_tensors[batch_idx].to(self.device)
            t_b = norm_t_targets[batch_idx].to(self.device)
            m_b = valid_mask_tensors[batch_idx].to(self.device)  # (B, 1, Hf, Wf)

            s_st, s_ae = self.student(x_b)
            ae_out = self.autoencoder(x_b)

            # Student-Teacher distance map on valid patches with hard mining
            d_st = torch.mean((t_b - s_st) ** 2, dim=1, keepdim=True)  # (B, 1, Hf, Wf)
            valid_d_st = d_st[m_b > 0.5]
            if valid_d_st.numel() > 0:
                q_hard = torch.quantile(valid_d_st.detach(), self.hard_mining_quantile)
                hard_vals = valid_d_st[valid_d_st >= q_hard]
                loss_st_hard = torch.mean(hard_vals) if hard_vals.numel() > 0 else torch.mean(valid_d_st)
                loss_st = 0.5 * loss_st_hard + 0.5 * torch.mean(valid_d_st)
            else:
                loss_st = torch.mean(d_st)

            # Synthetic out-of-distribution patch perturbation penalty for Student
            noise = torch.randn_like(x_b) * 1.25
            x_pert = x_b + noise
            s_st_pert, _ = self.student(x_pert)
            loss_pert = torch.mean((s_st_pert * m_b) ** 2) * 0.05

            # Autoencoder reconstruction loss on valid patches
            d_ae = torch.mean((t_b - ae_out) ** 2, dim=1, keepdim=True)
            valid_d_ae = d_ae[m_b > 0.5]
            loss_ae = torch.mean(valid_d_ae) if valid_d_ae.numel() > 0 else torch.mean(d_ae)

            # Student-Autoencoder consistency loss on valid patches
            d_st_ae = torch.mean((ae_out.detach() - s_ae) ** 2, dim=1, keepdim=True)
            valid_d_st_ae = d_st_ae[m_b > 0.5]
            loss_st_ae = torch.mean(valid_d_st_ae) if valid_d_st_ae.numel() > 0 else torch.mean(d_st_ae)

            total_loss = loss_st + loss_pert + loss_ae + loss_st_ae

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.student.parameters()) + list(self.autoencoder.parameters()),
                max_norm=5.0,
            )
            optimizer.step()
            scheduler.step()

            if step == 1 or step % 200 == 0 or step == self.train_steps:
                rec = {
                    "step": int(step),
                    "loss_total": float(total_loss.item()),
                    "loss_st": float(loss_st.item()),
                    "loss_ae": float(loss_ae.item()),
                    "loss_st_ae": float(loss_st_ae.item()),
                }
                self.training_history.append(rec)
                print(
                    f"  [EfficientAD step {step:4d}/{self.train_steps}] "
                    f"total={rec['loss_total']:.4f} (st={rec['loss_st']:.4f}, "
                    f"ae={rec['loss_ae']:.4f}, st_ae={rec['loss_st_ae']:.4f})"
                )

        self.student.eval()
        self.autoencoder.eval()

        # 3. Compute internal map normalization quantiles strictly on `internal_val_subset` of `train_normal`
        support_up = cv2.resize(
            self.support_mask.astype(np.uint8) * 255,
            (self.img_size[1], self.img_size[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        st_pixel_vals: List[np.ndarray] = []
        ae_pixel_vals: List[np.ndarray] = []

        for img, msk in zip(norm_imgs, norm_msks):
            rgb = self._apply_fill_rule(img, msk)
            t_in = self.transform(rgb).unsqueeze(0).to(self.device)
            m_st, m_ae = self._compute_raw_branch_maps(t_in)
            m_st_up = F.interpolate(m_st, size=self.img_size, mode="bilinear", align_corners=False).squeeze().cpu().numpy()
            m_ae_up = F.interpolate(m_ae, size=self.img_size, mode="bilinear", align_corners=False).squeeze().cpu().numpy()
            insp = cv2.bitwise_and(msk, support_up) > 0
            if np.any(insp):
                st_pixel_vals.append(m_st_up[insp])
                ae_pixel_vals.append(m_ae_up[insp])

        all_st_px = np.concatenate(st_pixel_vals, axis=0)
        all_ae_px = np.concatenate(ae_pixel_vals, axis=0)

        q_st_low = float(np.quantile(all_st_px, self.map_norm_q_low))
        q_st_high = float(np.quantile(all_st_px, self.map_norm_q_high))
        q_ae_low = float(np.quantile(all_ae_px, self.map_norm_q_low))
        q_ae_high = float(np.quantile(all_ae_px, self.map_norm_q_high))

        if q_st_high <= q_st_low + 1e-6:
            q_st_high = q_st_low + 1e-3
        if q_ae_high <= q_ae_low + 1e-6:
            q_ae_high = q_ae_low + 1e-3

        self.map_norm_stats = {
            "source_split": "train_normal_internal_holdout",
            "q_low_quantile": self.map_norm_q_low,
            "q_high_quantile": self.map_norm_q_high,
            "q_st_low": q_st_low,
            "q_st_high": q_st_high,
            "q_ae_low": q_ae_low,
            "q_ae_high": q_ae_high,
            "internal_norm_frames_count": len(norm_imgs),
            "internal_norm_videos_count": len(split_info["internal_val_video_ids"]),
        }

        self.metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "model_name": self.MODEL_NAME,
            "weight_identifier": self.weight_identifier,
            "backbone": self.teacher_backbone_name,
            "teacher_backbone": self.teacher_backbone_name,
            "teacher_layers": list(self.teacher_layers),
            "pretrained_weights": self.weight_identifier,
            "auxiliary_data_source": "synthetic_gaussian_patch_jitter_on_train_normal_only",
            "img_size": list(self.img_size),
            "input_shape": list(fit_imgs[0].shape[:2]),
            "fill_rule": self.fill_rule,
            "out_channels": self.out_channels,
            "ae_latent_dim": self.ae_latent_dim,
            "patch_grid": [hf, wf],
            "train_steps": self.train_steps,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "hard_mining_quantile": self.hard_mining_quantile,
            "gaussian_sigma": self.gaussian_sigma,
            "random_seed": self.random_seed,
            "train_samples_count": len(train_bundle["records"]),
            "fit_subset_samples_count": len(fit_imgs),
            "internal_norm_subset_samples_count": len(norm_imgs),
            "fit_video_ids": split_info["fit_video_ids"],
            "internal_norm_video_ids": split_info["internal_val_video_ids"],
            "fit_sample_ids": split_info["fit_sample_ids"],
            "internal_norm_sample_ids": split_info["internal_val_sample_ids"],
            "map_norm_stats": self.map_norm_stats,
            "training_history": self.training_history,
            "internal_normalization_note": (
                f"Teacher mean/std on {len(fit_imgs)} train_normal ROIs ({len(split_info['fit_video_ids'])} videos); "
                f"map quantiles q0.90/q0.995 on {len(norm_imgs)} held-out train_normal ROIs "
                f"({len(split_info['internal_val_video_ids'])} videos); strictly disjoint from val_calibration and test"
            ),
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
        Computes combined normalized local (Student-Teacher) + global (Autoencoder-Student)
        anomaly map at canonical (512, 256) resolution.
        """
        if self.teacher_mean is None or self.support_mask is None or self.map_norm_stats is None:
            raise RuntimeError("EfficientAD model is not fitted or loaded.")

        orig_h, orig_w = image_bgr.shape[:2]
        rgb = self._apply_fill_rule(image_bgr, valid_mask)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        hf, wf = self.patch_grid

        valid_grid = (self.downsample_mask(valid_mask, hf, wf) & self.support_mask).astype(np.float32)
        if not np.any(valid_grid > 0):
            valid_grid = self.support_mask.astype(np.float32)

        with torch.no_grad():
            m_st, m_ae = self._compute_raw_branch_maps(tensor)
            v_t = torch.from_numpy(valid_grid).view(1, 1, hf, wf).to(self.device)
            den_up = torch.clamp(
                F.interpolate(v_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False),
                min=1e-4,
            )
            m_st_up = F.interpolate(m_st * v_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False) / den_up
            m_ae_up = F.interpolate(m_ae * v_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False) / den_up

            q_st_low = float(self.map_norm_stats["q_st_low"])
            q_st_high = float(self.map_norm_stats["q_st_high"])
            q_ae_low = float(self.map_norm_stats["q_ae_low"])
            q_ae_high = float(self.map_norm_stats["q_ae_high"])

            norm_st = 0.1 * (m_st_up - q_st_low) / max(q_st_high - q_st_low, 1e-6)
            norm_ae = 0.1 * (m_ae_up - q_ae_low) / max(q_ae_high - q_ae_low, 1e-6)

            combined = 0.5 * torch.clamp(norm_st + 0.5, min=0.0) + 0.5 * torch.clamp(norm_ae + 0.5, min=0.0)
            raw_anomaly_map = combined.squeeze().detach().cpu().numpy().astype(np.float32)

        support_up = cv2.resize(
            (valid_grid > 0).astype(np.uint8) * 255,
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
        if self.teacher_mean is None or self.support_mask is None or self.map_norm_stats is None:
            raise RuntimeError("Cannot save unfitted EfficientAD model")

        ckpt_p = Path(checkpoint_path).resolve()

        def _do_save(tmp_p: Path) -> None:
            with open(tmp_p, "wb") as f:
                torch.save(
                    {
                        "schema_version": self.SCHEMA_VERSION,
                        "model_name": self.MODEL_NAME,
                        "weight_identifier": self.weight_identifier,
                        "teacher_backbone": self.teacher_backbone_name,
                        "teacher_layers": self.teacher_layers,
                        "img_size": self.img_size,
                        "fill_rule": self.fill_rule,
                        "out_channels": self.out_channels,
                        "ae_latent_dim": self.ae_latent_dim,
                        "gaussian_sigma": self.gaussian_sigma,
                        "min_patch_valid_ratio": self.min_patch_valid_ratio,
                        "min_patch_support_ratio": self.min_patch_support_ratio,
                        "random_seed": self.random_seed,
                        "patch_grid": self.patch_grid,
                        "teacher_proj_state": self.teacher_proj.state_dict(),
                        "teacher_mean": self.teacher_mean.detach().cpu(),
                        "teacher_std": self.teacher_std.detach().cpu(),
                        "student_state": self.student.state_dict(),
                        "autoencoder_state": self.autoencoder.state_dict(),
                        "support_mask": self.support_mask,
                        "map_norm_stats": self.map_norm_stats,
                        "training_history": self.training_history,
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
            raise FileNotFoundError(f"EfficientAD checkpoint not found: {ckpt_p}")

        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        schema = ckpt.get("schema_version")
        if schema != self.SCHEMA_VERSION:
            raise ValueError(f"EfficientAD schema mismatch: expected {self.SCHEMA_VERSION}, got {schema}")

        loaded_size = tuple(ckpt["img_size"])
        if expected_img_size is not None and loaded_size != tuple(expected_img_size):
            raise ValueError(f"EfficientAD img_size mismatch: expected {expected_img_size}, got {loaded_size}")

        out_ch = int(ckpt.get("out_channels", self.out_channels))
        lat_dim = int(ckpt.get("ae_latent_dim", self.ae_latent_dim))
        if (out_ch, lat_dim) != (self.out_channels, self.ae_latent_dim):
            self.out_channels = out_ch
            self.ae_latent_dim = lat_dim
            self._init_networks()

        self.img_size = loaded_size
        self.fill_rule = str(ckpt.get("fill_rule", self.fill_rule))
        self.gaussian_sigma = float(ckpt.get("gaussian_sigma", self.gaussian_sigma))
        self.min_patch_valid_ratio = float(ckpt.get("min_patch_valid_ratio", self.min_patch_valid_ratio))
        self.min_patch_support_ratio = float(ckpt.get("min_patch_support_ratio", self.min_patch_support_ratio))
        self.random_seed = int(ckpt.get("random_seed", self.random_seed))
        self.patch_grid = tuple(ckpt["patch_grid"])

        self.teacher_proj.load_state_dict(ckpt["teacher_proj_state"])
        self.teacher_proj.eval().to(self.device)
        self.teacher_mean = ckpt["teacher_mean"].to(self.device)
        self.teacher_std = ckpt["teacher_std"].to(self.device)
        self.student.load_state_dict(ckpt["student_state"])
        self.student.eval().to(self.device)
        self.autoencoder.load_state_dict(ckpt["autoencoder_state"])
        self.autoencoder.eval().to(self.device)
        self.support_mask = ckpt["support_mask"]
        self.map_norm_stats = dict(ckpt["map_norm_stats"])
        self.training_history = list(ckpt.get("training_history", []))
        self.metadata = dict(ckpt.get("metadata", {}))

        self._build_transform()

        if expected_hashes is not None:
            verify_provenance_hashes(self.metadata, expected_hashes, context="MaskAwareEfficientAD")

        return self.metadata
