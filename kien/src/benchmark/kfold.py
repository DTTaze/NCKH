"""
Cyclic 5-Fold Cross-Validation (Option B: 12 train_normal / 4 val_calibration / 4 test_normal)
for One-Class Frame-Level Anomaly Detection (`src.benchmark.kfold`).

Design:
- Partitions the 20 confirmed normal videos (`bình thường`) into 5 disjoint groups
  G1..G5 (4 videos per group) using the canonical Phase 2 `seed=42` permutation so that:
    * Fold 1: Train = G1+G2+G3 (12 vids), Val = G4 (4 vids), Test_Normal = G5 (4 vids)
      (100% identical to the single-split `phase2_run_02` baseline!)
    * Fold 2: Train = G2+G3+G4 (12 vids), Val = G5 (4 vids), Test_Normal = G1 (4 vids)
    * Fold 3: Train = G3+G4+G5 (12 vids), Val = G1 (4 vids), Test_Normal = G2 (4 vids)
    * Fold 4: Train = G4+G5+G1 (12 vids), Val = G2 (4 vids), Test_Normal = G3 (4 vids)
    * Fold 5: Train = G5+G1+G2 (12 vids), Val = G3 (4 vids), Test_Normal = G4 (4 vids)
- Across the 5 folds, every normal video is used 3 times in `train_normal`,
  1 time in `val_calibration`, and 1 time in `test_normal` (giving a complete
  20/20 video, 2,713-frame Out-of-Fold evaluation on independent normal bottles).
- Evaluates all 4 primary models (`PaDiM`, `PatchCore`, `EfficientAD`, `Reverse_Distillation`)
  on both:
    1. Standard Protocol (36 `test_anomaly` videos, 4,741 annotated frames per fold)
    2. Extended Protocol (36 `test_anomaly` videos + 4 independent `test_normal` videos = 40 test videos per fold)
"""

from __future__ import annotations

import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights

from src.benchmark import PRIMARY_ANOMALY_MODELS
from src.benchmark.data import (
    _load_roi_pairs,
    build_test_evaluation_plan,
    find_project_dir,
    get_comparison_dir,
    get_model_artifact_dir,
    get_phase2_run_dir,
    iter_video_reconstructed_rois,
    load_benchmark_config,
    load_phase2_config,
    load_phase2_dataset_bundle,
)
from src.benchmark.metrics import compute_frame_metrics
from src.benchmark.protocol import save_json_atomic
from src.benchmark.scoring import score_anomaly_map
from src.models.efficientad.adapter import MaskAwareEfficientAD
from src.models.patchcore.adapter import MaskAwarePatchCore
from src.models.reverse_distillation.adapter import MaskAwareReverseDistillation
from src.phase1.adapter import read_image, read_mask
from src.phase2.manifest import (
    enforce_train_normal_only,
    enforce_val_calibration_only,
    sample_train_records,
    validate_group_disjointness,
)
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.provenance import compute_sha256_file
from src.phase2.scoring import pool_anomaly_map


class SharedResNet18Backbone:
    """
    Shared frozen ResNet18 (`ResNet18_Weights.DEFAULT`) feature extractor and
    canonical RGB zero-fill transform used identically by PaDiM, PatchCore,
    EfficientAD, and Reverse Distillation.
    """

    def __init__(
        self,
        img_size: Tuple[int, int] = (512, 256),
        fill_rule: str = "zero",
        device: str = "cuda",
    ):
        self.img_size = (int(img_size[0]), int(img_size[1]))
        self.fill_rule = str(fill_rule)
        self.device = MaskAwarePaDiM._resolve_device(device)
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        self.model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.model.to(self.device)

        self._hooks: Dict[str, torch.Tensor] = {}
        for l_name in ("layer1", "layer2", "layer3"):
            mod = getattr(self.model, l_name)

            def _make_hook(name: str):
                def _hook(_m, _inp, out):
                    self._hooks[name] = out
                return _hook

            mod.register_forward_hook(_make_hook(l_name))

    def prepare_and_extract(
        self,
        image_bgr: np.ndarray,
        valid_mask: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Applies canonical fill rule and ImageNet normalization, then runs one
        forward pass of ResNet18 returning `(tensor, f1, f2, f3)` on `self.device`.
        """
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        if self.fill_rule == "zero":
            rgb[valid_mask == 0] = 0
        tensor = self.transform(rgb).unsqueeze(0).to(self.device)
        self._hooks.clear()
        with torch.no_grad():
            _ = self.model(tensor)
        return tensor, self._hooks["layer1"], self._hooks["layer2"], self._hooks["layer3"]


def predict_detector_from_shared_features(
    detector: Any,
    image_bgr: np.ndarray,
    valid_mask: np.ndarray,
    tensor: torch.Tensor,
    f1: torch.Tensor,
    f2: torch.Tensor,
    f3: torch.Tensor,
) -> Dict[str, Any]:
    """
    Computes the exact same `anomaly_map`, `raw_anomaly_map`, and `inspectable_mask`
    as `detector.predict(image_bgr, valid_mask)` while reusing the already-computed
    `tensor` and frozen ResNet18 pyramid `(f1, f2, f3)`.
    """
    orig_h, orig_w = image_bgr.shape[:2]

    if isinstance(detector, MaskAwarePaDiM):
        if detector.mean is None or detector.inv_cov is None or detector.support_mask is None:
            raise RuntimeError("PaDiM model is not fitted or loaded.")
        with torch.no_grad():
            hf, wf = f1.shape[2], f1.shape[3]
            f2_up = F.interpolate(f2, size=(hf, wf), mode="bilinear", align_corners=False)
            f3_up = F.interpolate(f3, size=(hf, wf), mode="bilinear", align_corners=False)
            cat = torch.cat([f1, f2_up, f3_up], dim=1)
            idx_dev = detector.idx.to(cat.device)
            feat = torch.index_select(cat, 1, idx_dev)  # (1, D, Hf, Wf)
            _, d, hf, wf = feat.shape
            p_total = hf * wf

            # Cache mean_flat and inv_cov on GPU device for fast bmm
            if getattr(detector, "_gpu_mean_flat", None) is None or detector._gpu_mean_flat.device != feat.device:
                detector._gpu_mean_flat = detector.mean.permute(1, 2, 0).reshape(p_total, d).to(feat.device)
                detector._gpu_inv_cov = detector.inv_cov.to(feat.device)

            feat_flat = feat.squeeze(0).permute(1, 2, 0).reshape(p_total, d)
            diff = feat_flat - detector._gpu_mean_flat
            dist_sq = torch.bmm(
                diff.unsqueeze(1),
                torch.bmm(detector._gpu_inv_cov, diff.unsqueeze(-1)),
            ).squeeze()
            dist = torch.sqrt(torch.clamp(dist_sq, min=0.0)).view(1, 1, hf, wf)
            dist_up = F.interpolate(dist, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            raw_anomaly_map = dist_up.squeeze().detach().cpu().numpy().astype(np.float32)

        if detector.gaussian_sigma > 0:
            smoothed_map = cv2.GaussianBlur(
                raw_anomaly_map, (0, 0), sigmaX=detector.gaussian_sigma, sigmaY=detector.gaussian_sigma
            )
        else:
            smoothed_map = raw_anomaly_map.copy()

        support_up = cv2.resize(
            detector.support_mask.astype(np.uint8) * 255,
            (orig_w, orig_h),
            interpolation=cv2.INTER_NEAREST,
        )
        inspectable_mask = cv2.bitwise_and(valid_mask, support_up)
        anomaly_map = smoothed_map.copy()
        anomaly_map[inspectable_mask == 0] = 0.0
        return {
            "anomaly_map": anomaly_map,
            "raw_anomaly_map": raw_anomaly_map,
            "inspectable_mask": inspectable_mask,
        }

    if isinstance(detector, MaskAwarePatchCore):
        if detector.memory_bank is None or detector.support_mask is None:
            raise RuntimeError("PatchCore model is not fitted or loaded.")
        with torch.no_grad():
            layer_map = {"layer1": f1, "layer2": f2, "layer3": f3}
            feats = [detector.local_pool(layer_map[name]) for name in detector.layers]
            hf, wf = feats[0].shape[2], feats[0].shape[3]
            aligned = [
                f if (f.shape[2], f.shape[3]) == (hf, wf)
                else F.interpolate(f, size=(hf, wf), mode="bilinear", align_corners=False)
                for f in feats
            ]
            feat = torch.cat(aligned, dim=1)
            _, c_dim, hf, wf = feat.shape
            patches = feat.squeeze(0).permute(1, 2, 0).reshape(hf * wf, c_dim)
            bank = detector.memory_bank.to(patches.device)
            dists = torch.cdist(patches, bank, p=2.0)
            k = min(detector.num_neighbors, int(bank.shape[0]))
            knn_dists, _ = torch.topk(dists, k=k, dim=1, largest=False, sorted=True)
            d_min = knn_dists[:, 0]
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
            valid_patch_grid = (detector.downsample_mask(valid_mask, hf, wf) & detector.support_mask).astype(np.float32)
            if not np.any(valid_patch_grid > 0):
                valid_patch_grid = detector.support_mask.astype(np.float32)
            v_grid_t = torch.from_numpy(valid_patch_grid).view(1, 1, hf, wf).to(feat.device)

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
        if detector.gaussian_sigma > 0 and np.any(imask_f > 0):
            num_s = cv2.GaussianBlur(raw_anomaly_map * imask_f, (0, 0), sigmaX=detector.gaussian_sigma, sigmaY=detector.gaussian_sigma)
            den_s = cv2.GaussianBlur(imask_f, (0, 0), sigmaX=detector.gaussian_sigma, sigmaY=detector.gaussian_sigma)
            anomaly_map = np.where(imask_f > 0, num_s / np.maximum(den_s, 1e-4), 0.0).astype(np.float32)
        else:
            anomaly_map = np.where(imask_f > 0, raw_anomaly_map, 0.0).astype(np.float32)
        return {
            "anomaly_map": anomaly_map,
            "raw_anomaly_map": raw_anomaly_map,
            "inspectable_mask": inspectable_mask,
        }

    if isinstance(detector, MaskAwareEfficientAD):
        if detector.teacher_mean is None or detector.support_mask is None or detector.map_norm_stats is None:
            raise RuntimeError("EfficientAD model is not fitted or loaded.")
        hf, wf = detector.patch_grid
        valid_grid = (detector.downsample_mask(valid_mask, hf, wf) & detector.support_mask).astype(np.float32)
        if not np.any(valid_grid > 0):
            valid_grid = detector.support_mask.astype(np.float32)
        with torch.no_grad():
            f3_up = F.interpolate(f3, size=(f2.shape[2], f2.shape[3]), mode="bilinear", align_corners=False)
            raw_t = detector.teacher_proj(torch.cat([f2, f3_up], dim=1))
            t_feat = (raw_t - detector.teacher_mean.to(raw_t.device)) / detector.teacher_std.to(raw_t.device)
            s_st, s_ae = detector.student(tensor)
            ae_out = detector.autoencoder(tensor)
            m_st = torch.mean((t_feat - s_st) ** 2, dim=1, keepdim=True)
            m_ae = torch.mean((ae_out - s_ae) ** 2, dim=1, keepdim=True)

            v_t = torch.from_numpy(valid_grid).view(1, 1, hf, wf).to(tensor.device)
            den_up = torch.clamp(
                F.interpolate(v_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False),
                min=1e-4,
            )
            m_st_up = F.interpolate(m_st * v_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False) / den_up
            m_ae_up = F.interpolate(m_ae * v_t, size=(orig_h, orig_w), mode="bilinear", align_corners=False) / den_up

            q_st_low = float(detector.map_norm_stats["q_st_low"])
            q_st_high = float(detector.map_norm_stats["q_st_high"])
            q_ae_low = float(detector.map_norm_stats["q_ae_low"])
            q_ae_high = float(detector.map_norm_stats["q_ae_high"])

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
        if detector.gaussian_sigma > 0 and np.any(imask_f > 0):
            num_s = cv2.GaussianBlur(raw_anomaly_map * imask_f, (0, 0), sigmaX=detector.gaussian_sigma, sigmaY=detector.gaussian_sigma)
            den_s = cv2.GaussianBlur(imask_f, (0, 0), sigmaX=detector.gaussian_sigma, sigmaY=detector.gaussian_sigma)
            anomaly_map = np.where(imask_f > 0, num_s / np.maximum(den_s, 1e-4), 0.0).astype(np.float32)
        else:
            anomaly_map = np.where(imask_f > 0, raw_anomaly_map, 0.0).astype(np.float32)
        return {
            "anomaly_map": anomaly_map,
            "raw_anomaly_map": raw_anomaly_map,
            "inspectable_mask": inspectable_mask,
        }

    if isinstance(detector, MaskAwareReverseDistillation):
        if detector.support_mask is None:
            raise RuntimeError("Reverse Distillation model is not fitted or loaded.")
        hf, wf = detector.patch_grid
        valid_l1 = (detector.downsample_mask(valid_mask, hf, wf) & detector.support_mask).astype(np.float32)
        if not np.any(valid_l1 > 0):
            valid_l1 = detector.support_mask.astype(np.float32)
        with torch.no_grad():
            r1, r2, r3 = detector.decoder(f1, f2, f3)
            d1 = detector._cosine_distance_map(f1, r1)
            d2 = detector._cosine_distance_map(f2, r2)
            d3 = detector._cosine_distance_map(f3, r3)

            m1 = torch.from_numpy(valid_l1).view(1, 1, hf, wf).to(tensor.device)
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
        if detector.gaussian_sigma > 0 and np.any(imask_f > 0):
            num_s = cv2.GaussianBlur(raw_anomaly_map * imask_f, (0, 0), sigmaX=detector.gaussian_sigma, sigmaY=detector.gaussian_sigma)
            den_s = cv2.GaussianBlur(imask_f, (0, 0), sigmaX=detector.gaussian_sigma, sigmaY=detector.gaussian_sigma)
            anomaly_map = np.where(imask_f > 0, num_s / np.maximum(den_s, 1e-4), 0.0).astype(np.float32)
        else:
            anomaly_map = np.where(imask_f > 0, raw_anomaly_map, 0.0).astype(np.float32)
        return {
            "anomaly_map": anomaly_map,
            "raw_anomaly_map": raw_anomaly_map,
            "inspectable_mask": inspectable_mask,
        }

    return detector.predict(image_bgr, valid_mask)


def build_cyclic_5fold_splits(
    manifest_records: List[Dict[str, Any]],
    seed: int = 42,
    min_time_delta_ms: float = 100.0,
    max_frames_per_video: int = 40,
) -> Dict[str, Any]:
    """
    Partitions the 20 confirmed normal videos (`bình thường`) into 5 disjoint groups
    G1..G5 (4 videos each) using the canonical Phase 2 `seed=42` permutation, and
    constructs the 5 cyclic folds (12 `train_normal` / 4 `val_calibration` / 4 `test_normal`).
    Verifies group disjointness on every fold.
    """
    normal_videos = sorted({
        str(r["video_id"])
        for r in manifest_records
        if r.get("category") == "bình thường" and r.get("label") == "normal"
    })
    if len(normal_videos) != 20:
        raise ValueError(f"Expected 20 confirmed normal videos, found {len(normal_videos)}")

    anomaly_videos = sorted({
        str(r["video_id"])
        for r in manifest_records
        if r.get("category") != "bình thường"
    })

    vid_to_relpath: Dict[str, str] = {}
    for r in manifest_records:
        vid_to_relpath.setdefault(str(r["video_id"]), str(r.get("video_relpath", r["video_id"])))

    rng = random.Random(int(seed))
    shuffled_normal = list(normal_videos)
    rng.shuffle(shuffled_normal)

    groups: List[List[str]] = [
        sorted(shuffled_normal[i * 4 : (i + 1) * 4])
        for i in range(5)
    ]

    folds: List[Dict[str, Any]] = []
    for f_idx in range(5):
        fold_num = f_idx + 1
        train_vids = sorted(groups[f_idx % 5] + groups[(f_idx + 1) % 5] + groups[(f_idx + 2) % 5])
        val_vids = sorted(groups[(f_idx + 3) % 5])
        test_norm_vids = sorted(groups[(f_idx + 4) % 5])

        fold_splits = {
            "train_normal": train_vids,
            "val_calibration": val_vids,
            "test_normal": test_norm_vids,
            "test_anomaly": anomaly_videos,
            "unlabeled_review": [],
        }
        validate_group_disjointness(fold_splits, manifest_records)

        train_set = set(train_vids)
        val_set = set(val_vids)
        test_norm_set = set(test_norm_vids)

        fold_records: List[Dict[str, Any]] = []
        for r in manifest_records:
            rec = dict(r)
            vid = str(rec["video_id"])
            if vid in train_set:
                rec["split"] = "train_normal"
                rec["label"] = "normal"
                rec["label_status"] = "confirmed"
            elif vid in val_set:
                rec["split"] = "val_calibration"
                rec["label"] = "normal"
                rec["label_status"] = "confirmed"
            elif vid in test_norm_set:
                rec["split"] = "test_normal"
                rec["label"] = "normal"
                rec["label_status"] = "confirmed"
            else:
                rec["split"] = "test_anomaly"
                rec["label"] = "anomaly"
                rec["label_status"] = "confirmed"
            fold_records.append(rec)

        selected_train_ids = sorted(
            sample_train_records(
                fold_records,
                min_time_delta_ms=float(min_time_delta_ms),
                max_frames_per_video=int(max_frames_per_video),
            )
        )
        val_records = sorted(
            [r for r in fold_records if r["split"] == "val_calibration"],
            key=lambda r: (str(r["video_id"]), int(r.get("bottle_id", 0)), int(r["frame_idx"]), str(r["sample_id"])),
        )
        test_norm_records = sorted(
            [r for r in fold_records if r["split"] == "test_normal"],
            key=lambda r: (str(r["video_id"]), int(r.get("bottle_id", 0)), int(r["frame_idx"]), str(r["sample_id"])),
        )

        # Enforce anti-leakage checks on every fold
        train_rec_map = {r["sample_id"]: r for r in fold_records if r["sample_id"] in set(selected_train_ids)}
        train_records = [train_rec_map[sid] for sid in selected_train_ids]
        enforce_train_normal_only(train_records, context=f"Fold-{fold_num}-train_normal")
        enforce_val_calibration_only(val_records, context=f"Fold-{fold_num}-val_calibration")

        folds.append({
            "fold": fold_num,
            "train_group_indices": [int((f_idx % 5) + 1), int(((f_idx + 1) % 5) + 1), int(((f_idx + 2) % 5) + 1)],
            "val_group_index": int(((f_idx + 3) % 5) + 1),
            "test_normal_group_index": int(((f_idx + 4) % 5) + 1),
            "splits": fold_splits,
            "train_normal_video_relpaths": [vid_to_relpath[v] for v in train_vids],
            "val_calibration_video_relpaths": [vid_to_relpath[v] for v in val_vids],
            "test_normal_video_relpaths": [vid_to_relpath[v] for v in test_norm_vids],
            "selected_train_sample_ids": selected_train_ids,
            "train_records": train_records,
            "val_records": val_records,
            "test_normal_records": test_norm_records,
            "n_train_videos": len(train_vids),
            "n_train_frames": len(train_records),
            "n_val_videos": len(val_vids),
            "n_val_frames": len(val_records),
            "n_test_normal_videos": len(test_norm_vids),
            "n_test_normal_frames": len(test_norm_records),
        })

    return {
        "seed": int(seed),
        "groups": {f"G{i + 1}": g for i, g in enumerate(groups)},
        "group_relpaths": {f"G{i + 1}": [vid_to_relpath[v] for v in g] for i, g in enumerate(groups)},
        "folds": folds,
    }


def calibrate_detector_from_val_scores(
    val_records: List[Dict[str, Any]],
    val_scores_by_sample_id: Dict[str, Dict[str, Any]],
    model_name: str,
    fold_num: int,
    frame_quantile: float = 0.99,
    primary_pooling: str = "max",
    quantile_aggregation: str = "video_mean",
) -> Dict[str, Any]:
    """
    Computes the `video_mean_q99` (and `pooled_q99`) calibration threshold strictly
    on the fold's 4 `val_calibration` normal videos.
    """
    enforce_val_calibration_only(val_records, context=f"Fold-{fold_num}-Calibrate-{model_name}")
    by_video_scores: Dict[str, List[float]] = {}
    all_scores: List[float] = []

    for rec in val_records:
        sid = str(rec["sample_id"])
        sc = float(val_scores_by_sample_id[sid]["score_primary"])
        vid = str(rec["video_id"])
        by_video_scores.setdefault(vid, []).append(sc)
        all_scores.append(sc)

    scores_arr = np.asarray(all_scores, dtype=np.float64)
    pooled_th = float(np.quantile(scores_arr, float(frame_quantile)))
    per_video_q = {
        vid: float(np.quantile(np.asarray(v_sc, dtype=np.float64), float(frame_quantile)))
        for vid, v_sc in sorted(by_video_scores.items())
    }
    video_mean_th = float(np.mean(list(per_video_q.values())))
    video_median_th = float(np.median(list(per_video_q.values())))

    if quantile_aggregation == "video_mean":
        selected_th = video_mean_th
    elif quantile_aggregation == "video_median":
        selected_th = video_median_th
    else:
        selected_th = pooled_th

    return {
        "fold": int(fold_num),
        "model_name": str(model_name),
        "source_split": "val_calibration",
        "primary_pooling": str(primary_pooling),
        "quantile_aggregation": str(quantile_aggregation),
        "target_frame_quantile": float(frame_quantile),
        "frame_threshold": float(selected_th),
        "video_mean_frame_threshold": float(video_mean_th),
        "video_median_frame_threshold": float(video_median_th),
        "pooled_frame_threshold": float(pooled_th),
        "per_video_frame_quantiles": per_video_q,
        "calibration_videos_count": len(by_video_scores),
        "calibration_video_ids": sorted(by_video_scores.keys()),
        "inspectable_frames": len(all_scores),
        "empirical_exceed_count": int(np.count_nonzero(scores_arr > selected_th)),
        "empirical_exceed_rate": float(np.count_nonzero(scores_arr > selected_th) / len(scores_arr)),
    }


def _instantiate_and_fit_fold_models(
    fold_info: Dict[str, Any],
    normal_images_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray]],
    cfg_bench: Dict[str, Any],
    provenance_hashes: Dict[str, Any],
    fold_dir: Path,
    project_dir: Path,
    run_dir: Path,
    reuse_fold1_checkpoints: bool = True,
) -> Dict[str, Any]:
    """
    Fits or loads all 4 primary models (`PaDiM`, `PatchCore`, `EfficientAD`, `Reverse_Distillation`)
    for a single fold `fold_info['fold']` and returns the dictionary of fitted detectors.
    """
    fold_num = int(fold_info["fold"])
    train_records = fold_info["train_records"]
    enforce_train_normal_only(train_records, context=f"Fit-Fold-{fold_num}")

    train_imgs = [normal_images_by_sid[r["sample_id"]][0] for r in train_records]
    train_msks = [normal_images_by_sid[r["sample_id"]][1] for r in train_records]
    train_vids = sorted({str(r["video_id"]) for r in train_records})
    train_grps = sorted({str(r.get("group_id", r["video_id"])) for r in train_records})

    train_bundle = {
        "records": train_records,
        "images_bgr": train_imgs,
        "masks": train_msks,
        "sample_ids": [r["sample_id"] for r in train_records],
        "video_ids": train_vids,
        "group_ids": train_grps,
        "provenance_hashes": provenance_hashes,
    }

    models_cfg = cfg_bench["models"]
    detectors: Dict[str, Any] = {}

    # 1. PaDiM
    m_padim = models_cfg["padim"]
    img_size = tuple(m_padim.get("img_size", [512, 256]))
    dev_padim = str(m_padim.get("device", "cuda"))
    padim_ckpt_dir = fold_dir / "padim" / "checkpoint"
    padim_ckpt_dir.mkdir(parents=True, exist_ok=True)
    padim_ckpt_path = padim_ckpt_dir / "padim_stats.pt"

    padim = MaskAwarePaDiM(
        d_dim=int(m_padim.get("d_dim", 100)),
        img_size=img_size,
        device=dev_padim,
        random_seed=int(m_padim.get("random_seed", 1024)),
        gaussian_sigma=float(m_padim.get("gaussian_sigma", 0.0)),
        min_patch_valid_ratio=float(m_padim.get("min_patch_valid_ratio", 0.5)),
        min_patch_support_ratio=float(m_padim.get("min_patch_support_ratio", 0.5)),
        fill_rule=str(m_padim.get("fill_rule", "zero")),
    )
    if fold_num == 1 and reuse_fold1_checkpoints and (run_dir / "artifacts" / "padim_stats.pt").is_file():
        padim.load(run_dir / "artifacts" / "padim_stats.pt")
        padim.save(padim_ckpt_path)
    elif padim_ckpt_path.is_file():
        padim.load(padim_ckpt_path)
    else:
        padim.fit(
            images_bgr=train_imgs,
            masks=train_msks,
            batch_size=16,
            metadata={"fold": fold_num, "train_video_ids": train_vids, **provenance_hashes},
        )
        padim.save(padim_ckpt_path)
    detectors["PaDiM"] = padim

    # 2. PatchCore
    m_pc = models_cfg["patchcore"]
    pc_ckpt_dir = fold_dir / "patchcore" / "checkpoint"
    pc_ckpt_dir.mkdir(parents=True, exist_ok=True)
    pc_ckpt_path = pc_ckpt_dir / "patchcore_memory_bank.pt"
    f1_pc_path = get_model_artifact_dir(project_dir, cfg_bench, "patchcore") / "checkpoint" / "patchcore_memory_bank.pt"

    patchcore = MaskAwarePatchCore(
        backbone=str(m_pc.get("backbone", "resnet18")),
        layers=tuple(m_pc.get("layers", ["layer2", "layer3"])),
        img_size=tuple(m_pc.get("img_size", [512, 256])),
        patch_kernel_size=int(m_pc.get("patch_kernel_size", 3)),
        coreset_sampling_ratio=float(m_pc.get("coreset_sampling_ratio", 0.10)),
        max_memory_bank_size=int(m_pc.get("max_memory_bank_size", 8192)),
        num_neighbors=int(m_pc.get("num_neighbors", 9)),
        gaussian_sigma=float(m_pc.get("gaussian_sigma", 2.0)),
        min_patch_valid_ratio=float(m_pc.get("min_patch_valid_ratio", 0.5)),
        min_patch_support_ratio=float(m_pc.get("min_patch_support_ratio", 0.5)),
        fill_rule=str(m_pc.get("fill_rule", "zero")),
        random_seed=int(m_pc.get("random_seed", 1024)),
        device=str(m_pc.get("device", "cuda")),
    )
    if fold_num == 1 and reuse_fold1_checkpoints and f1_pc_path.is_file():
        patchcore.load(f1_pc_path)
        patchcore.save(pc_ckpt_path)
    elif pc_ckpt_path.is_file():
        patchcore.load(pc_ckpt_path)
    else:
        patchcore.fit(
            images_bgr=train_imgs,
            masks=train_msks,
            batch_size=int(m_pc.get("batch_size", 16)),
            metadata={"fold": fold_num, "train_video_ids": train_vids, **provenance_hashes},
        )
        patchcore.save(pc_ckpt_path)
    detectors["PatchCore"] = patchcore

    # 3. EfficientAD
    m_ead = models_cfg["efficientad"]
    ead_ckpt_dir = fold_dir / "efficientad" / "checkpoint"
    ead_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ead_ckpt_path = ead_ckpt_dir / "efficientad_weights.pt"
    f1_ead_path = get_model_artifact_dir(project_dir, cfg_bench, "efficientad") / "checkpoint" / "efficientad_weights.pt"

    efficientad = MaskAwareEfficientAD(
        teacher_backbone=str(m_ead.get("teacher_backbone", "resnet18")),
        teacher_layers=tuple(m_ead.get("teacher_layers", ["layer2", "layer3"])),
        img_size=tuple(m_ead.get("img_size", [512, 256])),
        out_channels=int(m_ead.get("out_channels", 192)),
        ae_latent_dim=int(m_ead.get("ae_latent_dim", 128)),
        train_steps=int(m_ead.get("train_steps", 1200)),
        batch_size=int(m_ead.get("batch_size", 8)),
        learning_rate=float(m_ead.get("learning_rate", 0.001)),
        weight_decay=float(m_ead.get("weight_decay", 1e-5)),
        hard_mining_quantile=float(m_ead.get("hard_mining_quantile", 0.99)),
        internal_norm_video_count=int(m_ead.get("internal_norm_video_count", 3)),
        map_norm_q_low=float(m_ead.get("map_norm_q_low", 0.90)),
        map_norm_q_high=float(m_ead.get("map_norm_q_high", 0.995)),
        gaussian_sigma=float(m_ead.get("gaussian_sigma", 2.0)),
        min_patch_valid_ratio=float(m_ead.get("min_patch_valid_ratio", 0.5)),
        min_patch_support_ratio=float(m_ead.get("min_patch_support_ratio", 0.5)),
        fill_rule=str(m_ead.get("fill_rule", "zero")),
        random_seed=int(m_ead.get("random_seed", 1024)),
        device=str(m_ead.get("device", "cuda")),
    )
    if fold_num == 1 and reuse_fold1_checkpoints and f1_ead_path.is_file():
        efficientad.load(f1_ead_path)
        efficientad.save(ead_ckpt_path)
    elif ead_ckpt_path.is_file():
        efficientad.load(ead_ckpt_path)
    else:
        efficientad.fit(
            train_bundle=train_bundle,
            metadata={"fold": fold_num, "train_video_ids": train_vids, **provenance_hashes},
        )
        efficientad.save(ead_ckpt_path)
    detectors["EfficientAD"] = efficientad

    # 4. Reverse Distillation
    m_rd = models_cfg["reverse_distillation"]
    rd_ckpt_dir = fold_dir / "reverse_distillation" / "checkpoint"
    rd_ckpt_dir.mkdir(parents=True, exist_ok=True)
    rd_ckpt_path = rd_ckpt_dir / "reverse_distillation_weights.pt"
    f1_rd_path = (
        get_model_artifact_dir(project_dir, cfg_bench, "reverse_distillation")
        / "checkpoint"
        / "reverse_distillation_weights.pt"
    )

    rev_dist = MaskAwareReverseDistillation(
        backbone=str(m_rd.get("backbone", "resnet18")),
        layers=tuple(m_rd.get("layers", ["layer1", "layer2", "layer3"])),
        img_size=tuple(m_rd.get("img_size", [512, 256])),
        bottleneck_channels=int(m_rd.get("bottleneck_channels", 256)),
        epochs=int(m_rd.get("epochs", 30)),
        batch_size=int(m_rd.get("batch_size", 8)),
        learning_rate=float(m_rd.get("learning_rate", 0.002)),
        weight_decay=float(m_rd.get("weight_decay", 1e-5)),
        internal_monitor_video_count=int(m_rd.get("internal_monitor_video_count", 2)),
        gaussian_sigma=float(m_rd.get("gaussian_sigma", 2.0)),
        min_patch_valid_ratio=float(m_rd.get("min_patch_valid_ratio", 0.5)),
        min_patch_support_ratio=float(m_rd.get("min_patch_support_ratio", 0.5)),
        fill_rule=str(m_rd.get("fill_rule", "zero")),
        random_seed=int(m_rd.get("random_seed", 1024)),
        device=str(m_rd.get("device", "cuda")),
    )
    if fold_num == 1 and reuse_fold1_checkpoints and f1_rd_path.is_file():
        rev_dist.load(f1_rd_path)
        rev_dist.save(rd_ckpt_path)
    elif rd_ckpt_path.is_file():
        rev_dist.load(rd_ckpt_path)
    else:
        rev_dist.fit(
            train_bundle=train_bundle,
            metadata={"fold": fold_num, "train_video_ids": train_vids, **provenance_hashes},
        )
        rev_dist.save(rd_ckpt_path)
    detectors["Reverse_Distillation"] = rev_dist

    return detectors


def _generate_kfold_plots(
    summary_standard: pd.DataFrame,
    summary_extended: pd.DataFrame,
    oof_normal: pd.DataFrame,
    per_fold_standard: pd.DataFrame,
    output_path: Path,
) -> Path:
    """
    Generates a publication-ready 2x2 figure summarizing the 5-Fold Cross-Validation
    results across PaDiM, PatchCore, EfficientAD, and Reverse Distillation.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=160)
    models_order = list(PRIMARY_ANOMALY_MODELS)
    colors = {
        "PaDiM": "#1f77b4",
        "PatchCore": "#2ca02c",
        "EfficientAD": "#ff7f0e",
        "Reverse_Distillation": "#d62728",
    }

    # Panel A: Standard Protocol (36 Anomaly Videos, 4,741 frames) Mean ± Std
    ax = axes[0, 0]
    metrics_a = ["balanced_accuracy", "f1", "recall", "specificity", "auroc", "auprc"]
    labels_a = ["Balanced Acc", "F1", "Recall", "Specificity\n(In-Video)", "AUROC", "AUPRC"]
    x = np.arange(len(metrics_a))
    width = 0.19
    for idx, m in enumerate(models_order):
        row = summary_standard[summary_standard["model"] == m].iloc[0]
        means = [float(row[f"{k}_mean"]) for k in metrics_a]
        stds = [float(row[f"{k}_std"]) for k in metrics_a]
        ax.bar(
            x + (idx - 1.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=m,
            color=colors.get(m, "#555555"),
            alpha=0.88,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=9)
    ax.set_ylim(0.40, 1.05)
    ax.set_ylabel("Score (Mean ± Std across 5 Folds)")
    ax.set_title("A. Standard Benchmark (36 Anomaly Videos, 4,741 Frames / Fold)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    # Panel B: Extended Protocol (36 Anomaly + 4 Independent Normal Videos = 40 Videos / Fold)
    ax = axes[0, 1]
    metrics_b = ["balanced_accuracy", "f1", "recall", "specificity", "auroc", "auprc"]
    labels_b = ["Balanced Acc", "F1", "Recall", "Specificity\n(All Normal)", "AUROC", "AUPRC"]
    for idx, m in enumerate(models_order):
        row = summary_extended[summary_extended["model"] == m].iloc[0]
        means = [float(row[f"{k}_mean"]) for k in metrics_b]
        stds = [float(row[f"{k}_std"]) for k in metrics_b]
        ax.bar(
            x + (idx - 1.5) * width,
            means,
            width,
            yerr=stds,
            capsize=3,
            label=m,
            color=colors.get(m, "#555555"),
            alpha=0.88,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels_b, fontsize=9)
    ax.set_ylim(0.40, 1.05)
    ax.set_ylabel("Score (Mean ± Std across 5 Folds)")
    ax.set_title("B. Extended Benchmark (36 Anomaly + 4 Test_Normal Videos / Fold)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    # Panel C: Per-Fold Balanced Accuracy Trajectory across Folds 1..5
    ax = axes[1, 0]
    folds_x = [1, 2, 3, 4, 5]
    for m in models_order:
        sub = per_fold_standard[per_fold_standard["model"] == m].sort_values("fold")
        ax.plot(
            sub["fold"],
            sub["balanced_accuracy"],
            marker="o",
            linewidth=2.0,
            label=m,
            color=colors.get(m, "#555555"),
        )
    ax.set_xticks(folds_x)
    ax.set_xticklabels([f"Fold {k}" for k in folds_x])
    ax.set_ylim(0.65, 0.90)
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("C. Balanced Accuracy Stability Across Folds 1–5", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")

    # Panel D: Out-of-Fold (OOF) Specificity on All 20/20 Independent Normal Videos (2,713 Frames)
    ax = axes[1, 1]
    oof_ordered = oof_normal.set_index("model").loc[models_order].reset_index()
    bars = ax.bar(
        oof_ordered["model"],
        oof_ordered["oof_specificity"],
        color=[colors.get(m, "#555555") for m in oof_ordered["model"]],
        width=0.5,
        alpha=0.88,
    )
    for bar, (_, r) in zip(bars, oof_ordered.iterrows()):
        h = float(bar.get_height())
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(h + 0.012, 1.02),
            f"{h:.4f}\n(FP={int(r['oof_fp'])}/{int(r['oof_normal_frames'])})",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax.set_ylim(0.70, 1.06)
    ax.set_ylabel("Out-of-Fold Specificity (TN / N_normal)")
    ax.set_title("D. OOF Specificity on 20/20 Independent Normal Videos (2,713 Frames)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def _summarize_across_folds(per_fold_df: pd.DataFrame, models: Sequence[str]) -> pd.DataFrame:
    metric_cols = [
        "threshold",
        "recall",
        "specificity",
        "precision",
        "f1",
        "balanced_accuracy",
        "accuracy",
        "auroc",
        "auprc",
        "recall_at_spec_99",
        "false_alarm_rate_locked",
        "fp_per_1000_normal",
        "tp",
        "fp",
        "fn",
        "tn",
    ]
    rows: List[Dict[str, Any]] = []
    for m in models:
        sub = per_fold_df[per_fold_df["model"] == m].sort_values("fold")
        if sub.empty:
            continue
        rec: Dict[str, Any] = {
            "model": m,
            "n_folds": int(len(sub)),
            "n_videos_mean": float(sub["n_videos"].mean()),
            "n_frames_mean": float(sub["n_frames"].mean()),
        }
        for col in metric_cols:
            vals = sub[col].to_numpy(dtype=float)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            rec[f"{col}_mean"] = round(mean_v, 6)
            rec[f"{col}_std"] = round(std_v, 6)
            rec[f"{col}_min"] = round(float(np.min(vals)), 6)
            rec[f"{col}_max"] = round(float(np.max(vals)), 6)
            if col not in ("tp", "fp", "fn", "tn", "fp_per_1000_normal", "threshold"):
                rec[f"{col}_mean_pm_std"] = f"{mean_v:.4f} ± {std_v:.4f}"
            elif col == "threshold":
                rec[f"{col}_mean_pm_std"] = f"{mean_v:.4f} ± {std_v:.4f}"
        rows.append(rec)
    return pd.DataFrame(rows)


def run_cyclic_5fold_benchmark(
    project_dir: Optional[Path] = None,
    config_relpath: str = "configs/frame_anomaly_models.yaml",
    device_override: str = "cuda",
    reuse_fold1_checkpoints: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Executes the full Option B Cyclic 5-Fold Cross-Validation (12 train_normal /
    4 val_calibration / 4 test_normal + 36 test_anomaly videos) across all 4
    primary models (`PaDiM`, `PatchCore`, `EfficientAD`, `Reverse_Distillation`).
    """
    t_start = time.perf_counter()
    project = find_project_dir(project_dir)
    cfg_bench = load_benchmark_config(project, config_relpath)
    cfg2 = load_phase2_config(project, cfg_bench)
    run_dir = get_phase2_run_dir(project, cfg_bench)
    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    dataset_dir = bundle["dataset_dir"]
    provenance_hashes = bundle["provenance_hashes"]
    study_id = str(cfg_bench.get("study_id", "pilot_phase2_run_02"))

    kfold_root = (
        project
        / cfg_bench.get("paths", {}).get("benchmark_output_base_dir", "output/model_benchmark")
        / study_id
        / "kfold_5fold"
    ).resolve()
    kfold_root.mkdir(parents=True, exist_ok=True)

    # 1. Build Cyclic 5-Fold splits on the 20 normal videos
    kfold_plan = build_cyclic_5fold_splits(
        manifest_records=bundle["records"],
        seed=42,
        min_time_delta_ms=100.0,
        max_frames_per_video=40,
    )

    # Save kfold_splits.json summary (without full manifest record dicts)
    splits_doc = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": study_id,
        "protocol": "Option_B_Cyclic_5Fold_12Train_4Val_4TestNormal_36TestAnomaly",
        "seed": kfold_plan["seed"],
        "groups": kfold_plan["groups"],
        "group_relpaths": kfold_plan["group_relpaths"],
        "folds": [
            {
                "fold": f["fold"],
                "train_group_indices": f["train_group_indices"],
                "val_group_index": f["val_group_index"],
                "test_normal_group_index": f["test_normal_group_index"],
                "n_train_videos": f["n_train_videos"],
                "n_train_frames": f["n_train_frames"],
                "n_val_videos": f["n_val_videos"],
                "n_val_frames": f["n_val_frames"],
                "n_test_normal_videos": f["n_test_normal_videos"],
                "n_test_normal_frames": f["n_test_normal_frames"],
                "train_normal_videos": f["splits"]["train_normal"],
                "val_calibration_videos": f["splits"]["val_calibration"],
                "test_normal_videos": f["splits"]["test_normal"],
                "train_normal_video_relpaths": f["train_normal_video_relpaths"],
                "val_calibration_video_relpaths": f["val_calibration_video_relpaths"],
                "test_normal_video_relpaths": f["test_normal_video_relpaths"],
                "selected_train_sample_ids": f["selected_train_sample_ids"],
            }
            for f in kfold_plan["folds"]
        ],
    }
    save_json_atomic(kfold_root / "kfold_splits.json", splits_doc)

    # 2. Preload all normal ROI & valid_mask pairs (supports both metadata and legacy_png backends) into RAM once
    normal_records = sorted(
        [
            r for r in bundle["records"]
            if r.get("category") == "bình thường" and r.get("label") == "normal"
        ],
        key=lambda r: (str(r["video_id"]), int(r.get("bottle_id", 0)), int(r["frame_idx"]), str(r["sample_id"])),
    )
    if verbose:
        print(f"[K-Fold] Preloading {len(normal_records)} normal ROI frames across 20 normal videos...")
    norm_imgs, norm_msks = _load_roi_pairs(
        normal_records,
        dataset_dir=dataset_dir,
        expected_hw=(512, 256),
        context="KFold-Normal",
    )
    normal_images_by_sid: Dict[str, Tuple[np.ndarray, np.ndarray]] = {
        str(r["sample_id"]): (img, msk)
        for r, img, msk in zip(normal_records, norm_imgs, norm_msks)
    }

    # 3. Fit or load all 4 models for Folds 1..5
    detectors_by_fold: Dict[int, Dict[str, Any]] = {}
    for fold_info in kfold_plan["folds"]:
        fold_num = int(fold_info["fold"])
        fold_dir = kfold_root / f"fold_{fold_num:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        if verbose:
            print(
                f"\n==================== Fitting Fold {fold_num}/5 "
                f"(train={fold_info['n_train_frames']} ROIs/12 vids, "
                f"val={fold_info['n_val_frames']} ROIs/4 vids, "
                f"test_normal={fold_info['n_test_normal_frames']} ROIs/4 vids) ===================="
            )
        detectors_by_fold[fold_num] = _instantiate_and_fit_fold_models(
            fold_info=fold_info,
            normal_images_by_sid=normal_images_by_sid,
            cfg_bench=cfg_bench,
            provenance_hashes=provenance_hashes,
            fold_dir=fold_dir,
            project_dir=project,
            run_dir=run_dir,
            reuse_fold1_checkpoints=reuse_fold1_checkpoints,
        )

    # 4. Initialize shared ResNet18 backbone and verify parity against detector.predict()
    shared_backbone = SharedResNet18Backbone(
        img_size=(512, 256),
        fill_rule="zero",
        device=device_override,
    )
    sample_sid = sorted(normal_images_by_sid.keys())[0]
    s_img, s_msk = normal_images_by_sid[sample_sid]
    s_tensor, s_f1, s_f2, s_f3 = shared_backbone.prepare_and_extract(s_img, s_msk)
    for m_name, det in detectors_by_fold[1].items():
        ref_out = det.predict(s_img, s_msk)
        fast_out = predict_detector_from_shared_features(det, s_img, s_msk, s_tensor, s_f1, s_f2, s_f3)
        diff = float(np.max(np.abs(ref_out["anomaly_map"] - fast_out["anomaly_map"])))
        if diff >= 1e-4:
            raise RuntimeError(f"Shared backbone parity check failed for {m_name}: max_diff={diff}")
    if verbose:
        print("\n[K-Fold] Verified shared ResNet18 backbone parity (<1e-4 max diff) across all 4 model types.")

    cal_cfg = cfg_bench.get("calibration", {})
    primary_pooling = str(cal_cfg.get("primary_pooling", "max"))
    frame_quantile = float(cal_cfg.get("frame_quantile", 0.99))
    quantile_agg = str(cal_cfg.get("quantile_aggregation", "video_mean"))
    top_k = int(cal_cfg.get("top_k", 50))
    top_pct = float(cal_cfg.get("top_pct", 0.01))

    # 5. Single pass over all 2,713 normal frames to score each fold's val_calibration & test_normal frames
    # Build lookup: sample_id -> list of (fold_num, role) where role in ("val_calibration", "test_normal")
    sid_to_fold_roles: Dict[str, List[Tuple[int, str]]] = {}
    for fold_info in kfold_plan["folds"]:
        f_num = int(fold_info["fold"])
        for r in fold_info["val_records"]:
            sid_to_fold_roles.setdefault(str(r["sample_id"]), []).append((f_num, "val_calibration"))
        for r in fold_info["test_normal_records"]:
            sid_to_fold_roles.setdefault(str(r["sample_id"]), []).append((f_num, "test_normal"))

    # Storage: fold_num -> model_name -> sample_id -> pooled_dict
    val_pooled_by_fold: Dict[int, Dict[str, Dict[str, Dict[str, Any]]]] = {
        f: {m: {} for m in PRIMARY_ANOMALY_MODELS} for f in range(1, 6)
    }
    test_norm_pooled_by_fold: Dict[int, Dict[str, Dict[str, Dict[str, Any]]]] = {
        f: {m: {} for m in PRIMARY_ANOMALY_MODELS} for f in range(1, 6)
    }

    if verbose:
        print(f"[K-Fold] Scoring 2,713 normal frames across their respective val_calibration and test_normal folds...")
    t_norm = time.perf_counter()
    for r in sorted(normal_records, key=lambda x: str(x["sample_id"])):
        sid = str(r["sample_id"])
        roles = sid_to_fold_roles.get(sid, [])
        if not roles:
            continue
        img, msk = normal_images_by_sid[sid]
        tensor, f1, f2, f3 = shared_backbone.prepare_and_extract(img, msk)
        for f_num, role in roles:
            for m_name in PRIMARY_ANOMALY_MODELS:
                det = detectors_by_fold[f_num][m_name]
                out = predict_detector_from_shared_features(det, img, msk, tensor, f1, f2, f3)
                pooled = pool_anomaly_map(
                    out["anomaly_map"],
                    out["inspectable_mask"],
                    primary=primary_pooling,
                    top_k=top_k,
                    top_pct=top_pct,
                )
                if role == "val_calibration":
                    val_pooled_by_fold[f_num][m_name][sid] = pooled
                else:
                    test_norm_pooled_by_fold[f_num][m_name][sid] = pooled
    if verbose:
        print(f"[K-Fold] Completed all val_calibration & test_normal scoring in {time.perf_counter() - t_norm:.1f}s.")

    # 6. Calibrate thresholds on val_calibration for all 5 folds × 4 models
    calibrations_by_fold: Dict[int, Dict[str, Dict[str, Any]]] = {f: {} for f in range(1, 6)}
    thresholds_by_fold: Dict[int, Dict[str, float]] = {f: {} for f in range(1, 6)}

    for fold_info in kfold_plan["folds"]:
        f_num = int(fold_info["fold"])
        fold_dir = kfold_root / f"fold_{f_num:02d}"
        for m_name in PRIMARY_ANOMALY_MODELS:
            cal_doc = calibrate_detector_from_val_scores(
                val_records=fold_info["val_records"],
                val_scores_by_sample_id=val_pooled_by_fold[f_num][m_name],
                model_name=m_name,
                fold_num=f_num,
                frame_quantile=frame_quantile,
                primary_pooling=primary_pooling,
                quantile_aggregation=quantile_agg,
            )
            calibrations_by_fold[f_num][m_name] = cal_doc
            thresholds_by_fold[f_num][m_name] = float(cal_doc["frame_threshold"])
            m_folder = m_name.lower()
            save_json_atomic(fold_dir / m_folder / "calibration.json", cal_doc)
        if verbose:
            th_str = ", ".join(f"{m}={thresholds_by_fold[f_num][m]:.4f}" for m in PRIMARY_ANOMALY_MODELS)
            print(f"  [Fold {f_num} Thresholds ({quantile_agg}_q{frame_quantile})] {th_str}")

    # 7. Build test_normal DataFrame for all 5 folds × 4 models
    test_normal_rows: List[Dict[str, Any]] = []
    for fold_info in kfold_plan["folds"]:
        f_num = int(fold_info["fold"])
        for r in fold_info["test_normal_records"]:
            sid = str(r["sample_id"])
            vid_rel = str(r.get("video_relpath", r["video_id"])).replace("\\", "/")
            for m_name in PRIMARY_ANOMALY_MODELS:
                pooled = test_norm_pooled_by_fold[f_num][m_name][sid]
                sc = float(pooled["score_primary"])
                th = thresholds_by_fold[f_num][m_name]
                test_normal_rows.append({
                    "fold": f_num,
                    "model": m_name,
                    "video": vid_rel,
                    "frame_idx": int(r["frame_idx"]),
                    "timestamp_ms": float(r.get("timestamp_ms", 0.0)),
                    "category": "bình thường",
                    "label": 0,
                    "split": "test_normal",
                    "score": sc,
                    "threshold": th,
                    "pred": int(sc >= th),
                    "score_max": float(pooled["score_max"]),
                    "score_top_pct": float(pooled["score_top_pct"]),
                    "score_top_k": float(pooled["score_top_k"]),
                    "inspectable_pixels": int(pooled["valid_pixel_count"]),
                    "mask_coverage": float(pooled["mask_coverage"]),
                })
    test_normal_all_df = pd.DataFrame(test_normal_rows)

    # 8. Single pass over all 32 `test_anomaly` videos across Folds 1..5
    # (Strictly excludes the 4 `test_normal` videos of Fold 1 from `test_anomaly_all_df`
    # so that G5 is not duplicated in Fold 1 or leaked into Folds 2..5!)
    eval_plan = build_test_evaluation_plan(
        project_dir=project,
        run_dir=run_dir,
        cfg2=cfg2,
        include_unverified=False,
        include_train_val=False,
    )
    plan = [(k, d, s) for k, d, s in eval_plan["plan"] if s["split"] == "test_anomaly"]
    total_anom_frames = sum(s["selected"] for _, _, s in plan)

    # Check if Fold 1 already has verified test_frame_scores.csv on disk
    fold1_existing_dfs: List[pd.DataFrame] = []
    can_reuse_fold1_scores = reuse_fold1_checkpoints
    if can_reuse_fold1_scores:
        for m_name in PRIMARY_ANOMALY_MODELS:
            art_dir = get_model_artifact_dir(project, cfg_bench, m_name)
            sc_p = art_dir / "test_frame_scores.csv"
            if sc_p.is_file():
                df_m = pd.read_csv(sc_p)
                df_m = df_m[df_m["split"] == "test_anomaly"].copy()
                if len(df_m) == total_anom_frames:
                    df_m["fold"] = 1
                    # Re-apply Fold 1 threshold in case needed
                    th1 = thresholds_by_fold[1][m_name]
                    df_m["threshold"] = th1
                    df_m["pred"] = (df_m["score"].to_numpy(dtype=float) >= th1).astype(int)
                    fold1_existing_dfs.append(df_m[[
                        "fold", "model", "video", "frame_idx", "timestamp_ms", "category",
                        "label", "split", "score", "threshold", "pred", "score_max",
                        "score_top_pct", "score_top_k", "inspectable_pixels", "mask_coverage",
                    ]])
                else:
                    can_reuse_fold1_scores = False
                    break
            else:
                can_reuse_fold1_scores = False
                break

    folds_to_score_anomaly = [2, 3, 4, 5] if (can_reuse_fold1_scores and len(fold1_existing_dfs) == 4) else [1, 2, 3, 4, 5]
    cache_root = project / cfg_bench.get("paths", {}).get("roi_cache_dir", "cache/benchmark_test_rois")
    prep_hash = str(provenance_hashes.get("preprocessing_hash", ""))

    if verbose:
        print(
            f"\n[K-Fold] Single-pass scoring of {total_anom_frames} frames across {len(plan)} test_anomaly videos "
            f"for Folds {folds_to_score_anomaly}..."
        )

    t_anom = time.perf_counter()
    anomaly_rows: List[Dict[str, Any]] = []
    for v_idx, (key, doc, summary) in enumerate(plan, start=1):
        t_v = time.perf_counter()
        for idx, ann, roi, mask, err in iter_video_reconstructed_rois(
            doc,
            expected_img_size=(512, 256),
            cache_root=cache_root,
            preprocessing_hash=prep_hash,
        ):
            if err is not None or roi is None or mask is None:
                raise RuntimeError(f"Failed to load ROI for {doc['rel']} frame {idx}: {err}")
            tensor, f1, f2, f3 = shared_backbone.prepare_and_extract(roi, mask)
            for f_num in folds_to_score_anomaly:
                for m_name in PRIMARY_ANOMALY_MODELS:
                    det = detectors_by_fold[f_num][m_name]
                    out = predict_detector_from_shared_features(det, roi, mask, tensor, f1, f2, f3)
                    th = thresholds_by_fold[f_num][m_name]
                    scored = score_anomaly_map(
                        out["anomaly_map"],
                        out["inspectable_mask"],
                        threshold=th,
                        primary_pooling=primary_pooling,
                        top_k=top_k,
                        top_pct=top_pct,
                        expected_shape=(512, 256),
                        model_name=m_name,
                    )
                    anomaly_rows.append({
                        "fold": f_num,
                        "model": m_name,
                        "video": doc["rel"],
                        "frame_idx": int(idx),
                        "timestamp_ms": ann.get("timestamp_ms"),
                        "category": doc["rel"].split("/")[0],
                        "label": int(ann["label"]),
                        "split": summary["split"],
                        "score": scored["score"],
                        "threshold": scored["threshold"],
                        "pred": scored["pred"],
                        "score_max": scored["score_max"],
                        "score_top_pct": scored["score_top_pct"],
                        "score_top_k": scored["score_top_k"],
                        "inspectable_pixels": scored["inspectable_pixels"],
                        "mask_coverage": scored["mask_coverage"],
                    })
        if verbose and (v_idx % 6 == 0 or v_idx == len(plan)):
            print(f"  [{v_idx:2d}/{len(plan)} videos] {doc['rel']} ({time.perf_counter() - t_v:.1f}s)")

    if verbose:
        print(f"[K-Fold] Completed 36-video test_anomaly scoring in {time.perf_counter() - t_anom:.1f}s.")

    test_anomaly_all_df = pd.DataFrame(anomaly_rows)
    if can_reuse_fold1_scores and len(fold1_existing_dfs) == 4:
        test_anomaly_all_df = pd.concat([*fold1_existing_dfs, test_anomaly_all_df], ignore_index=True)

    test_anomaly_all_df = test_anomaly_all_df.sort_values(["fold", "model", "video", "frame_idx"]).reset_index(drop=True)
    test_normal_all_df = test_normal_all_df.sort_values(["fold", "model", "video", "frame_idx"]).reset_index(drop=True)

    # Save per-fold score CSVs
    for f_num in range(1, 6):
        fold_dir = kfold_root / f"fold_{f_num:02d}"
        sub_a = test_anomaly_all_df[test_anomaly_all_df["fold"] == f_num]
        sub_n = test_normal_all_df[test_normal_all_df["fold"] == f_num]
        sub_a.to_csv(fold_dir / "test_anomaly_scores.csv", index=False, encoding="utf-8-sig")
        sub_n.to_csv(fold_dir / "test_normal_scores.csv", index=False, encoding="utf-8-sig")

    # 9. Compute Per-Fold & Summary Tables for Standard (36 videos) and Extended (36 + 4 = 40 videos)
    per_fold_std_rows: List[Dict[str, Any]] = []
    per_fold_ext_rows: List[Dict[str, Any]] = []
    per_fold_cat_rows: List[Dict[str, Any]] = []

    for f_num in range(1, 6):
        sub_a_f = test_anomaly_all_df[test_anomaly_all_df["fold"] == f_num]
        sub_n_f = test_normal_all_df[test_normal_all_df["fold"] == f_num]
        sub_ext_f = pd.concat([sub_a_f, sub_n_f], ignore_index=True)

        for m_name in PRIMARY_ANOMALY_MODELS:
            th = thresholds_by_fold[f_num][m_name]
            m_std = sub_a_f[sub_a_f["model"] == m_name]
            m_ext = sub_ext_f[sub_ext_f["model"] == m_name]
            m_norm_only = sub_n_f[sub_n_f["model"] == m_name]

            std_metrics = compute_frame_metrics(m_std)
            ext_metrics = compute_frame_metrics(m_ext)
            norm_metrics = compute_frame_metrics(m_norm_only)

            per_fold_std_rows.append({
                "fold": f_num,
                "protocol": "standard_36_anomaly_videos",
                "model": m_name,
                "threshold": th,
                **std_metrics,
            })
            per_fold_ext_rows.append({
                "fold": f_num,
                "protocol": "extended_36_anomaly_plus_4_test_normal_videos",
                "model": m_name,
                "threshold": th,
                **ext_metrics,
                "independent_test_normal_videos": int(norm_metrics["n_videos"]),
                "independent_test_normal_frames": int(norm_metrics["n_frames"]),
                "independent_test_normal_fp": int(norm_metrics["fp"]),
                "independent_test_normal_tn": int(norm_metrics["tn"]),
                "independent_test_normal_specificity": float(norm_metrics["specificity"]),
                "independent_test_normal_fpr": float(norm_metrics["false_alarm_rate_locked"]),
            })

            for cat, grp in m_ext.groupby("category"):
                c_m = compute_frame_metrics(grp)
                per_fold_cat_rows.append({
                    "fold": f_num,
                    "model": m_name,
                    "category": str(cat),
                    "threshold": th,
                    **c_m,
                })

    per_fold_standard_df = pd.DataFrame(per_fold_std_rows)
    per_fold_extended_df = pd.DataFrame(per_fold_ext_rows)
    per_fold_category_df = pd.DataFrame(per_fold_cat_rows)

    summary_standard_df = _summarize_across_folds(per_fold_standard_df, PRIMARY_ANOMALY_MODELS)
    summary_extended_df = _summarize_across_folds(per_fold_extended_df, PRIMARY_ANOMALY_MODELS)

    # 10. Out-of-Fold (OOF) Evaluation on ALL 20/20 Independent Normal Videos (2,713 frames)
    oof_rows: List[Dict[str, Any]] = []
    for m_name in PRIMARY_ANOMALY_MODELS:
        m_oof = test_normal_all_df[test_normal_all_df["model"] == m_name]
        oof_m = compute_frame_metrics(m_oof)
        fold_specs = per_fold_extended_df[per_fold_extended_df["model"] == m_name]["independent_test_normal_specificity"].to_numpy(dtype=float)
        oof_rows.append({
            "model": m_name,
            "oof_normal_videos": int(oof_m["n_videos"]),
            "oof_normal_frames": int(oof_m["n_frames"]),
            "oof_tn": int(oof_m["tn"]),
            "oof_fp": int(oof_m["fp"]),
            "oof_specificity": round(float(oof_m["specificity"]), 6),
            "oof_false_positive_rate": round(float(oof_m["false_alarm_rate_locked"]), 6),
            "oof_fp_per_1000_normal": round(float(oof_m["fp_per_1000_normal"]), 4),
            "fold_specificity_mean": round(float(np.mean(fold_specs)), 6),
            "fold_specificity_std": round(float(np.std(fold_specs, ddof=1)), 6),
            "fold_specificity_mean_pm_std": f"{np.mean(fold_specs):.4f} ± {np.std(fold_specs, ddof=1):.4f}",
        })
    oof_normal_df = pd.DataFrame(oof_rows)

    # 11. Category-level 5-Fold Mean ± Std summary
    cat_summary_rows: List[Dict[str, Any]] = []
    for (cat, m_name), grp in per_fold_category_df.groupby(["category", "model"]):
        rec_c: Dict[str, Any] = {
            "category": str(cat),
            "model": str(m_name),
            "n_folds": int(len(grp)),
            "n_videos_per_fold": float(grp["n_videos"].mean()),
            "n_frames_per_fold": float(grp["n_frames"].mean()),
        }
        for col in ("recall", "specificity", "f1", "balanced_accuracy", "auroc", "auprc"):
            vals = grp[col].dropna().to_numpy(dtype=float)
            if len(vals) > 0:
                m_v = float(np.mean(vals))
                s_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                rec_c[f"{col}_mean"] = round(m_v, 6)
                rec_c[f"{col}_std"] = round(s_v, 6)
                rec_c[f"{col}_mean_pm_std"] = f"{m_v:.4f} ± {s_v:.4f}"
            else:
                rec_c[f"{col}_mean"] = np.nan
                rec_c[f"{col}_std"] = np.nan
                rec_c[f"{col}_mean_pm_std"] = "N/A"
        cat_summary_rows.append(rec_c)
    category_summary_df = pd.DataFrame(cat_summary_rows)

    # Save all CSVs into both `kfold_root` and `comparison/` directory
    comp_dir = get_comparison_dir(project, cfg_bench, study_id=study_id)
    comp_dir.mkdir(parents=True, exist_ok=True)

    output_tables = {
        "kfold_per_fold_metrics_standard": per_fold_standard_df,
        "kfold_summary_standard": summary_standard_df,
        "kfold_per_fold_metrics_extended": per_fold_extended_df,
        "kfold_summary_extended": summary_extended_df,
        "kfold_independent_test_normal_oof": oof_normal_df,
        "kfold_by_category_summary": category_summary_df,
    }
    for name, df_out in output_tables.items():
        df_out.to_csv(kfold_root / f"{name}.csv", index=False, encoding="utf-8-sig")
        df_out.to_csv(comp_dir / f"{name}.csv", index=False, encoding="utf-8-sig")

    plot_path = _generate_kfold_plots(
        summary_standard=summary_standard_df,
        summary_extended=summary_extended_df,
        oof_normal=oof_normal_df,
        per_fold_standard=per_fold_standard_df,
        output_path=kfold_root / "kfold_comparison_plots.png",
    )
    _generate_kfold_plots(
        summary_standard=summary_standard_df,
        summary_extended=summary_extended_df,
        oof_normal=oof_normal_df,
        per_fold_standard=per_fold_standard_df,
        output_path=comp_dir / "kfold_comparison_plots.png",
    )

    elapsed_total = time.perf_counter() - t_start
    summary_json = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": study_id,
        "protocol": "Option_B_Cyclic_5Fold_12Train_4Val_4TestNormal_36TestAnomaly",
        "runtime_seconds": round(elapsed_total, 2),
        "n_folds": 5,
        "n_normal_videos_total": 20,
        "n_normal_frames_total": int(len(normal_records)),
        "n_anomaly_videos_total": int(len(plan)),
        "n_anomaly_annotated_frames_total": int(total_anom_frames),
        "thresholds_by_fold": thresholds_by_fold,
        "kfold_root": str(kfold_root),
        "plot_path": str(plot_path),
    }
    save_json_atomic(kfold_root / "kfold_protocol_summary.json", summary_json)
    save_json_atomic(comp_dir / "kfold_protocol_summary.json", summary_json)

    if verbose:
        print(f"\n==================== 5-Fold Benchmark Complete ({elapsed_total:.1f}s) ====================")
        print("\n--- TABLE 1: Standard Protocol (36 Anomaly Videos, 4,741 Frames / Fold) [Mean ± Std] ---")
        cols_show = [
            "model", "threshold_mean_pm_std", "balanced_accuracy_mean_pm_std",
            "f1_mean_pm_std", "recall_mean_pm_std", "specificity_mean_pm_std",
            "auroc_mean_pm_std", "auprc_mean_pm_std",
        ]
        print(summary_standard_df[cols_show].to_string(index=False))

        print("\n--- TABLE 2: Extended Protocol (36 Anomaly + 4 Independent Normal Videos = 40 Videos / Fold) [Mean ± Std] ---")
        print(summary_extended_df[cols_show].to_string(index=False))

        print("\n--- TABLE 3: Out-of-Fold (OOF) Specificity on 20/20 Independent Normal Videos (2,713 Frames) ---")
        print(oof_normal_df[[
            "model", "oof_normal_videos", "oof_normal_frames", "oof_tn", "oof_fp",
            "oof_specificity", "oof_false_positive_rate", "fold_specificity_mean_pm_std",
        ]].to_string(index=False))

    return {
        "kfold_root": kfold_root,
        "tables": output_tables,
        "plot_path": plot_path,
        "summary": summary_json,
    }
