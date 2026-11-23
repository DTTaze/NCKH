"""
Mask-Aware Reverse Distillation Anomaly Detector (`src.models.reverse_distillation.adapter`).

Reference:
Deng & Li, "Anomaly Detection via Reverse Distillation from One-Class Embedding", CVPR 2022.

Implements:
- Frozen pretrained ResNet18 multi-scale encoder (`layer1`, `layer2`, `layer3`)
- Multi-scale Feature Fusion (MFF) + One-Class Bottleneck Embedding (OCE) module
- Multi-scale Reverse Decoder reconstructing (`layer3`, `layer2`, `layer1`) feature pyramids
- Mask-aware multi-scale cosine distance loss and anomaly map aggregation
- Two-phase training on `train_normal`:
  (1) Selects `best_epoch` using a video-disjoint internal monitor subset of `train_normal`
      (strictly without looking at `val_calibration` or `test_*`)
  (2) Refits the decoder on all 12/12 `train_normal` videos (all 439 ROIs) for `best_epoch` epochs
      so full training diversity matches PaDiM and PatchCore
- Mask-normalized multi-scale bilinear upsampling and mask-normalized Gaussian smoothing
  preventing outside-mask background scores from bleeding into `inspectable_mask`
"""

from __future__ import annotations

import copy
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


class _ResUpsampleBlock(nn.Module):
    """Residual upsampling block for the Reverse Distillation decoder."""

    def __init__(self, in_ch: int, out_ch: int, scale_factor: int = 2):
        super().__init__()
        self.scale_factor = int(scale_factor)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.scale_factor > 1:
            x_up = F.interpolate(x, scale_factor=self.scale_factor, mode="bilinear", align_corners=False)
        else:
            x_up = x
        identity = self.skip(x_up)
        out = self.relu(self.bn1(self.conv1(x_up)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class _OneClassBottleneckAndDecoder(nn.Module):
    """
    One-Class Embedding (OCE) bottleneck and multi-scale reverse decoder
    for ResNet18 encoder stages:
      f1: (B, 64, 128, 64)
      f2: (B, 128, 64, 32)
      f3: (B, 256, 32, 16)
    """

    def __init__(self, bottleneck_channels: int = 256):
        super().__init__()
        self.down1 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.down2 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.down3 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.oce = nn.Sequential(
            nn.Conv2d(512, bottleneck_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_channels, bottleneck_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True),
        )

        self.dec3_block = _ResUpsampleBlock(bottleneck_channels, 256, scale_factor=2)
        self.head3 = nn.Conv2d(256, 256, kernel_size=1, stride=1, bias=True)

        self.dec2_block = _ResUpsampleBlock(256, 128, scale_factor=2)
        self.head2 = nn.Conv2d(128, 128, kernel_size=1, stride=1, bias=True)

        self.dec1_block = _ResUpsampleBlock(128, 64, scale_factor=2)
        self.head1 = nn.Conv2d(64, 64, kernel_size=1, stride=1, bias=True)

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m1 = self.down1(f1)
        m2 = self.down2(f2)
        m3 = self.down3(f3)
        fused = torch.cat([m1, m2, m3], dim=1)
        z = self.oce(fused)

        d3 = self.dec3_block(z)
        r3 = self.head3(d3)

        d2 = self.dec2_block(d3)
        r2 = self.head2(d2)

        d1 = self.dec1_block(d2)
        r1 = self.head1(d1)

        return r1, r2, r3


class MaskAwareReverseDistillation:
    """
    Mask-Aware Reverse Distillation Detector for canonical 512x256 liquid ROIs.
    """

    MODEL_NAME = "Reverse_Distillation"
    SCHEMA_VERSION = SCHEMA_VERSION

    def __init__(
        self,
        backbone: str = "resnet18",
        layers: Sequence[str] = ("layer1", "layer2", "layer3"),
        img_size: Tuple[int, int] = (512, 256),
        bottleneck_channels: int = 256,
        epochs: int = 30,
        batch_size: int = 8,
        learning_rate: float = 0.002,
        weight_decay: float = 1e-5,
        internal_monitor_video_count: int = 2,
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
        self.bottleneck_channels = int(bottleneck_channels)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.internal_monitor_video_count = int(internal_monitor_video_count)
        self.gaussian_sigma = float(gaussian_sigma)
        self.min_patch_valid_ratio = float(min_patch_valid_ratio)
        self.min_patch_support_ratio = float(min_patch_support_ratio)
        self.fill_rule = str(fill_rule)
        self.random_seed = int(random_seed)

        self.device = MaskAwarePaDiM._resolve_device(device)
        self._build_transform()
        self._init_networks()

        self.support_mask: Optional[np.ndarray] = None        # (128, 64) bool at layer1 scale
        self.patch_grid: Tuple[int, int] = (self.img_size[0] // 4, self.img_size[1] // 4)
        self.training_history: List[Dict[str, Any]] = []
        self.best_epoch: Optional[int] = None
        self.best_monitor_loss: Optional[float] = None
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

        if self.backbone_name != "resnet18":
            raise ValueError(f"Unsupported Reverse Distillation backbone: {self.backbone_name!r}")

        self.weight_identifier = "torchvision.models.ResNet18_Weights.DEFAULT"
        self.encoder = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.to(self.device)

        self._enc_hooks: Dict[str, torch.Tensor] = {}
        for l_name in self.layers:
            mod = getattr(self.encoder, l_name)

            def _make_hook(name: str):
                def _hook(_m, _inp, out):
                    self._enc_hooks[name] = out
                return _hook

            mod.register_forward_hook(_make_hook(l_name))

        self.decoder = _OneClassBottleneckAndDecoder(
            bottleneck_channels=self.bottleneck_channels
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

    def _extract_encoder_pyramid(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._enc_hooks.clear()
        with torch.no_grad():
            _ = self.encoder(x)
        return self._enc_hooks["layer1"], self._enc_hooks["layer2"], self._enc_hooks["layer3"]

    @staticmethod
    def _cosine_distance_map(f_enc: torch.Tensor, f_dec: torch.Tensor) -> torch.Tensor:
        cos_sim = F.cosine_similarity(f_enc, f_dec, dim=1, eps=1e-6).unsqueeze(1)
        return torch.clamp(1.0 - cos_sim, min=0.0)

    def _multi_scale_masked_loss(
        self,
        x: torch.Tensor,
        mask_l1: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        f1, f2, f3 = self._extract_encoder_pyramid(x)
        r1, r2, r3 = self.decoder(f1, f2, f3)

        d1 = self._cosine_distance_map(f1, r1)  # (B, 1, 128, 64)
        d2 = self._cosine_distance_map(f2, r2)  # (B, 1, 64, 32)
        d3 = self._cosine_distance_map(f3, r3)  # (B, 1, 32, 16)

        m1 = mask_l1
        m2 = (F.avg_pool2d(m1, kernel_size=2, stride=2) >= 0.5).float()
        m3 = (F.avg_pool2d(m2, kernel_size=2, stride=2) >= 0.5).float()

        def _masked_mean(d: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
            valid = d[m > 0.5]
            return torch.mean(valid) if valid.numel() > 0 else torch.mean(d)

        l1 = _masked_mean(d1, m1)
        l2 = _masked_mean(d2, m2)
        l3 = _masked_mean(d3, m3)
        total = (l1 + l2 + l3) / 3.0
        return total, {
            "loss_total": float(total.item()),
            "loss_s1": float(l1.item()),
            "loss_s2": float(l2.item()),
            "loss_s3": float(l3.item()),
        }

    def _compute_border_hotspot_diagnostic(
        self,
        images_bgr: List[np.ndarray],
        masks: List[np.ndarray],
    ) -> Dict[str, float]:
        border_vals: List[np.ndarray] = []
        interior_vals: List[np.ndarray] = []
        kernel = np.ones((7, 7), dtype=np.uint8)

        for img, msk in zip(images_bgr[:32], masks[:32]):
            out = self.predict(img, msk)
            amap = out["anomaly_map"]
            imask = (out["inspectable_mask"] > 0).astype(np.uint8)
            eroded = cv2.erode(imask, kernel, iterations=1)
            border_ring = (imask == 1) & (eroded == 0)
            interior = eroded == 1
            if np.any(border_ring):
                border_vals.append(amap[border_ring])
            if np.any(interior):
                interior_vals.append(amap[interior])

        b_mean = float(np.mean(np.concatenate(border_vals))) if border_vals else 0.0
        i_mean = float(np.mean(np.concatenate(interior_vals))) if interior_vals else 1e-6
        return {
            "border_ring_mean_score": round(b_mean, 6),
            "interior_mean_score": round(i_mean, 6),
            "border_to_interior_ratio": round(b_mean / max(i_mean, 1e-6), 4),
        }

    def fit(
        self,
        train_bundle: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Phase 1: Trains on video-disjoint fit subset and monitors on internal normal
                 monitor subset (all strictly from `train_normal`) to select `best_epoch`.
        Phase 2: Refits decoder from the same seed on ALL 12/12 `train_normal` videos
                 (all 439 ROIs) for `best_epoch` epochs so the final checkpoint uses
                 100% of `train_normal` diversity (fair parity with PaDiM & PatchCore).
        """
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)

        split_info = split_train_normal_by_video(
            train_bundle,
            holdout_video_count=self.internal_monitor_video_count,
            seed=self.random_seed,
        )
        fit_imgs = split_info["fit_images_bgr"]
        fit_msks = split_info["fit_masks"]
        mon_imgs = split_info["internal_val_images_bgr"]
        mon_msks = split_info["internal_val_masks"]

        hf, wf = self.img_size[0] // 4, self.img_size[1] // 4  # (128, 64) at layer1
        self.patch_grid = (hf, wf)

        all_l1_masks = [self.downsample_mask(m, hf, wf) for m in train_bundle["masks"]]
        support_counts = np.sum(np.stack(all_l1_masks, axis=0), axis=0)
        min_support = max(3, int(len(train_bundle["masks"]) * self.min_patch_support_ratio))
        self.support_mask = support_counts >= min_support

        def _prepare_subset(imgs: List[np.ndarray], msks: List[np.ndarray]) -> Tuple[torch.Tensor, torch.Tensor]:
            t_list: List[torch.Tensor] = []
            m_list: List[np.ndarray] = []
            for img, msk in zip(imgs, msks):
                rgb = self._apply_fill_rule(img, msk)
                t_list.append(self.transform(rgb))
                m_l1 = self.downsample_mask(msk, hf, wf) & self.support_mask
                m_list.append(m_l1)
            tensors = torch.stack(t_list)
            masks_t = torch.from_numpy(np.stack(m_list, axis=0)).unsqueeze(1).float()
            return tensors, masks_t

        fit_tensors, fit_masks_t = _prepare_subset(fit_imgs, fit_msks)
        mon_tensors, mon_masks_t = _prepare_subset(mon_imgs, mon_msks)
        n_fit = len(fit_imgs)
        n_mon = len(mon_imgs)

        # Save initial decoder weights so Phase 2 starts from identical initialization
        init_decoder_state = copy.deepcopy(self.decoder.state_dict())

        optimizer = torch.optim.AdamW(
            self.decoder.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.epochs,
            eta_min=self.learning_rate * 0.05,
        )

        rng = np.random.default_rng(self.random_seed)
        self.training_history = []
        best_loss = float("inf")
        best_epoch = 1

        for epoch in range(1, self.epochs + 1):
            self.decoder.train()
            perm = rng.permutation(n_fit)
            epoch_train_losses: List[float] = []

            for i in range(0, n_fit, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = fit_tensors[idx].to(self.device)
                mb = fit_masks_t[idx].to(self.device)

                loss, _ = self._multi_scale_masked_loss(xb, mb)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.decoder.parameters(), max_norm=5.0)
                optimizer.step()
                epoch_train_losses.append(float(loss.item()))

            scheduler.step()

            self.decoder.eval()
            mon_losses: List[float] = []
            with torch.no_grad():
                for i in range(0, n_mon, self.batch_size):
                    xb = mon_tensors[i : i + self.batch_size].to(self.device)
                    mb = mon_masks_t[i : i + self.batch_size].to(self.device)
                    m_loss, _ = self._multi_scale_masked_loss(xb, mb)
                    mon_losses.append(float(m_loss.item()))

            mean_train_loss = float(np.mean(epoch_train_losses))
            mean_mon_loss = float(np.mean(mon_losses))

            if mean_mon_loss < best_loss:
                best_loss = mean_mon_loss
                best_epoch = epoch

            rec = {
                "epoch": int(epoch),
                "train_cosine_loss": round(mean_train_loss, 6),
                "internal_monitor_cosine_loss": round(mean_mon_loss, 6),
                "overfit_gap": round(mean_mon_loss - mean_train_loss, 6),
                "is_best": bool(epoch == best_epoch),
            }
            self.training_history.append(rec)
            if epoch == 1 or epoch % 5 == 0 or epoch == self.epochs:
                print(
                    f"  [ReverseDistillation Phase-1 epoch {epoch:2d}/{self.epochs}] "
                    f"train_loss={mean_train_loss:.5f}, monitor_loss={mean_mon_loss:.5f} "
                    f"(best_epoch={best_epoch}, best_monitor={best_loss:.5f})"
                )

        # Phase 2: Refit on ALL 12/12 train_normal videos (all 439 ROIs) for `best_epoch` epochs
        all_tensors = torch.cat([fit_tensors, mon_tensors], dim=0)
        all_masks_t = torch.cat([fit_masks_t, mon_masks_t], dim=0)
        n_all = int(all_tensors.shape[0])

        self.decoder.load_state_dict(init_decoder_state)
        optimizer_full = torch.optim.AdamW(
            self.decoder.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler_full = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_full,
            T_max=max(1, best_epoch),
            eta_min=self.learning_rate * 0.05,
        )
        rng_full = np.random.default_rng(self.random_seed)
        final_full_loss = 0.0
        for epoch in range(1, best_epoch + 1):
            self.decoder.train()
            perm = rng_full.permutation(n_all)
            ep_losses: List[float] = []
            for i in range(0, n_all, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = all_tensors[idx].to(self.device)
                mb = all_masks_t[idx].to(self.device)
                loss, _ = self._multi_scale_masked_loss(xb, mb)
                optimizer_full.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.decoder.parameters(), max_norm=5.0)
                optimizer_full.step()
                ep_losses.append(float(loss.item()))
            scheduler_full.step()
            final_full_loss = float(np.mean(ep_losses))

        self.decoder.eval()
        self.best_epoch = int(best_epoch)
        self.best_monitor_loss = float(best_loss)
        print(
            f"  [ReverseDistillation Phase-2 refit] Trained on all {n_all} train_normal ROIs "
            f"for best_epoch={best_epoch} (final_train_loss={final_full_loss:.5f})"
        )

        hotspot_diag = self._compute_border_hotspot_diagnostic(mon_imgs, mon_msks)

        self.metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "model_name": self.MODEL_NAME,
            "weight_identifier": self.weight_identifier,
            "backbone": self.backbone_name,
            "pretrained_weights": self.weight_identifier,
            "layers": list(self.layers),
            "img_size": list(self.img_size),
            "input_shape": list(fit_imgs[0].shape[:2]),
            "fill_rule": self.fill_rule,
            "bottleneck_channels": self.bottleneck_channels,
            "patch_grid": [hf, wf],
            "multi_scale_grids": [[128, 64], [64, 32], [32, 16]],
            "epochs": self.epochs,
            "best_epoch": self.best_epoch,
            "best_internal_monitor_loss": self.best_monitor_loss,
            "final_full_train_loss": round(final_full_loss, 6),
            "checkpoint_selection_policy": (
                "Phase 1 selects best_epoch on video-disjoint internal monitor subset of train_normal; "
                "Phase 2 refits decoder on all 12/12 train_normal videos for best_epoch epochs "
                "(zero val_calibration or test frames used)"
            ),
            "optimizer": "AdamW",
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "gaussian_sigma": self.gaussian_sigma,
            "random_seed": self.random_seed,
            "train_samples_count": len(train_bundle["records"]),
            "fit_subset_samples_count": n_fit,
            "internal_monitor_subset_samples_count": n_mon,
            "fit_video_ids": split_info["fit_video_ids"],
            "internal_monitor_video_ids": split_info["internal_val_video_ids"],
            "fit_sample_ids": split_info["fit_sample_ids"],
            "internal_monitor_sample_ids": split_info["internal_val_sample_ids"],
            "border_hotspot_diagnostic": hotspot_diag,
            "training_history": self.training_history,
            "internal_normalization_note": (
                f"Best epoch {self.best_epoch}/{self.epochs} selected on {n_mon} internal monitor ROIs, "
                f"then refitted on all {n_all} train_normal ROIs (12 videos); "
                "mask-normalized multi-scale cosine upsampling and smoothing"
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
        Computes multi-scale cosine anomaly map and inspectable mask at
        canonical (512, 256) resolution using mask-normalized bilinear upsampling
        and mask-normalized Gaussian smoothing so outside-mask scores never bleed inward.
        """
        if self.support_mask is None:
            raise RuntimeError("Reverse Distillation model is not fitted or loaded.")

        orig_h, orig_w = image_bgr.shape[:2]
        rgb = self._apply_fill_rule(image_bgr, valid_mask)
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        hf, wf = self.patch_grid  # (128, 64)

        valid_l1 = (self.downsample_mask(valid_mask, hf, wf) & self.support_mask).astype(np.float32)
        if not np.any(valid_l1 > 0):
            valid_l1 = self.support_mask.astype(np.float32)

        with torch.no_grad():
            f1, f2, f3 = self._extract_encoder_pyramid(tensor)
            r1, r2, r3 = self.decoder(f1, f2, f3)

            d1 = self._cosine_distance_map(f1, r1)  # (1, 1, 128, 64)
            d2 = self._cosine_distance_map(f2, r2)  # (1, 1, 64, 32)
            d3 = self._cosine_distance_map(f3, r3)  # (1, 1, 32, 16)

            m1 = torch.from_numpy(valid_l1).view(1, 1, hf, wf).to(self.device)
            m2 = (F.avg_pool2d(m1, kernel_size=2, stride=2) >= 0.5).float()
            m3 = (F.avg_pool2d(m2, kernel_size=2, stride=2) >= 0.5).float()

            def _mask_norm_upsample(d: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
                num = F.interpolate(d * m, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                den = F.interpolate(m, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                return num / torch.clamp(den, min=1e-4)

            u1 = _mask_norm_upsample(d1, m1)
            u2 = _mask_norm_upsample(d2, m2)
            u3 = _mask_norm_upsample(d3, m3)

            combined = (u1 + u2 + u3) / 3.0
            raw_anomaly_map = combined.squeeze().detach().cpu().numpy().astype(np.float32)

        support_up = cv2.resize(
            (valid_l1 > 0).astype(np.uint8) * 255,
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
        if self.support_mask is None:
            raise RuntimeError("Cannot save unfitted Reverse Distillation model")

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
                        "bottleneck_channels": self.bottleneck_channels,
                        "gaussian_sigma": self.gaussian_sigma,
                        "min_patch_valid_ratio": self.min_patch_valid_ratio,
                        "min_patch_support_ratio": self.min_patch_support_ratio,
                        "random_seed": self.random_seed,
                        "patch_grid": self.patch_grid,
                        "best_epoch": self.best_epoch,
                        "best_monitor_loss": self.best_monitor_loss,
                        "decoder_state": self.decoder.state_dict(),
                        "support_mask": self.support_mask,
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
            raise FileNotFoundError(f"Reverse Distillation checkpoint not found: {ckpt_p}")

        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        schema = ckpt.get("schema_version")
        if schema != self.SCHEMA_VERSION:
            raise ValueError(f"Reverse Distillation schema mismatch: expected {self.SCHEMA_VERSION}, got {schema}")

        loaded_size = tuple(ckpt["img_size"])
        if expected_img_size is not None and loaded_size != tuple(expected_img_size):
            raise ValueError(
                f"Reverse Distillation img_size mismatch: expected {expected_img_size}, got {loaded_size}"
            )

        b_ch = int(ckpt.get("bottleneck_channels", self.bottleneck_channels))
        if b_ch != self.bottleneck_channels:
            self.bottleneck_channels = b_ch
            self._init_networks()

        self.img_size = loaded_size
        self.fill_rule = str(ckpt.get("fill_rule", self.fill_rule))
        self.gaussian_sigma = float(ckpt.get("gaussian_sigma", self.gaussian_sigma))
        self.min_patch_valid_ratio = float(ckpt.get("min_patch_valid_ratio", self.min_patch_valid_ratio))
        self.min_patch_support_ratio = float(ckpt.get("min_patch_support_ratio", self.min_patch_support_ratio))
        self.random_seed = int(ckpt.get("random_seed", self.random_seed))
        self.patch_grid = tuple(ckpt["patch_grid"])
        self.best_epoch = ckpt.get("best_epoch")
        self.best_monitor_loss = ckpt.get("best_monitor_loss")

        self.decoder.load_state_dict(ckpt["decoder_state"])
        self.decoder.eval().to(self.device)
        self.support_mask = ckpt["support_mask"]
        self.training_history = list(ckpt.get("training_history", []))
        self.metadata = dict(ckpt.get("metadata", {}))

        self._build_transform()

        if expected_hashes is not None:
            verify_provenance_hashes(self.metadata, expected_hashes, context="MaskAwareReverseDistillation")

        return self.metadata
