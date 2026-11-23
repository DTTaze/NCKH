"""
Phase 2 Computer Vision Reference Model and Residual Anomaly Scoring.

Implements Milestone D & P1 requirements:
- Pixel-wise robust normal reference fitting (median B, robust sigma = 1.4826 * MAD)
- Noise floor prevention of infinite scores where MAD=0
- Multi-cue residual signals: Intensity (primary baseline), Gradient, DoG, Temporal (ablation)
- Strict support and valid mask enforcement
- Checkpoint provenance and schema validation
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from .provenance import SCHEMA_VERSION, atomic_save, verify_fingerprint


class CVReferenceModel:
    """
    Normal reference model based on pixel-wise robust statistics.
    Learned strictly on confirmed train_normal frames.
    """

    SCHEMA_VERSION = SCHEMA_VERSION

    def __init__(
        self,
        noise_floor: float = 2.0,
        min_support_count: int = 5,
        dog_sigma1: float = 1.0,
        dog_sigma2: float = 3.0,
        temporal_max_dt_ms: float = 150.0,
        default_cue_weights: Optional[Dict[str, float]] = None,
    ):
        self.noise_floor = float(noise_floor)
        self.min_support_count = int(min_support_count)
        self.dog_sigma1 = float(dog_sigma1)
        self.dog_sigma2 = float(dog_sigma2)
        self.temporal_max_dt_ms = float(temporal_max_dt_ms)
        self.default_cue_weights = default_cue_weights or {
            "intensity": 1.0,
            "gradient": 0.0,
            "dog": 0.0,
            "temporal": 0.0,
        }

        # Fitted statistics
        self.median_intensity: Optional[np.ndarray] = None    # (H, W) float32
        self.sigma_intensity: Optional[np.ndarray] = None     # (H, W) float32
        self.median_gradient: Optional[np.ndarray] = None     # (H, W) float32
        self.sigma_gradient: Optional[np.ndarray] = None      # (H, W) float32
        self.median_dog: Optional[np.ndarray] = None          # (H, W) float32
        self.sigma_dog: Optional[np.ndarray] = None           # (H, W) float32
        self.support_mask: Optional[np.ndarray] = None        # (H, W) uint8 (0 or 255)
        self.valid_counts: Optional[np.ndarray] = None        # (H, W) int32
        self.metadata: Dict[str, Any] = {}

        # Temporal state tracker for consecutive frames
        self._last_video_id: Optional[str] = None
        self._last_bottle_id: Optional[int] = None
        self._last_timestamp_ms: Optional[float] = None
        self._last_gray: Optional[np.ndarray] = None
        self._last_mask: Optional[np.ndarray] = None

    def reset_temporal_state(self) -> None:
        self._last_video_id = None
        self._last_bottle_id = None
        self._last_timestamp_ms = None
        self._last_gray = None
        self._last_mask = None

    def _compute_gradient_mag(self, gray: np.ndarray) -> np.ndarray:
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(dx, dy)

    def _compute_dog(self, gray: np.ndarray) -> np.ndarray:
        g1 = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=self.dog_sigma1, sigmaY=self.dog_sigma1)
        g2 = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigmaX=self.dog_sigma2, sigmaY=self.dog_sigma2)
        return g1 - g2

    def fit(
        self,
        images_bgr: List[np.ndarray],
        valid_masks: List[np.ndarray],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Fit robust statistics across training normal frames.
        """
        if not images_bgr:
            raise ValueError("images_bgr list is empty for fitting CV reference!")

        n_samples = len(images_bgr)
        h, w = images_bgr[0].shape[:2]

        # Allocate arrays for pixel collections
        intensity_stack = np.zeros((n_samples, h, w), dtype=np.float32)
        grad_stack = np.zeros((n_samples, h, w), dtype=np.float32)
        dog_stack = np.zeros((n_samples, h, w), dtype=np.float32)
        mask_stack = np.zeros((n_samples, h, w), dtype=bool)

        for i, (img, msk) in enumerate(zip(images_bgr, valid_masks)):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img.copy()
            intensity_stack[i] = gray.astype(np.float32)
            grad_stack[i] = self._compute_gradient_mag(gray)
            dog_stack[i] = self._compute_dog(gray)
            mask_stack[i] = (msk > 0)

        # Pixel-wise counts of valid samples
        valid_counts = np.sum(mask_stack, axis=0).astype(np.int32)
        support_mask = (valid_counts >= self.min_support_count).astype(np.uint8) * 255

        # Initialize statistics arrays
        med_int = np.zeros((h, w), dtype=np.float32)
        sig_int = np.full((h, w), self.noise_floor, dtype=np.float32)
        med_grad = np.zeros((h, w), dtype=np.float32)
        sig_grad = np.full((h, w), self.noise_floor, dtype=np.float32)
        med_dog = np.zeros((h, w), dtype=np.float32)
        sig_dog = np.full((h, w), self.noise_floor, dtype=np.float32)

        # For each pixel with support, compute median and MAD
        supported_pixels = np.argwhere(support_mask > 0)
        for y, x in supported_pixels:
            valid_idx = mask_stack[:, y, x]
            # Intensity
            vals_int = intensity_stack[valid_idx, y, x]
            m_int = float(np.median(vals_int))
            mad_int = float(np.median(np.abs(vals_int - m_int)))
            med_int[y, x] = m_int
            sig_int[y, x] = max(1.4826 * mad_int, self.noise_floor)

            # Gradient
            vals_grad = grad_stack[valid_idx, y, x]
            m_grad = float(np.median(vals_grad))
            mad_grad = float(np.median(np.abs(vals_grad - m_grad)))
            med_grad[y, x] = m_grad
            sig_grad[y, x] = max(1.4826 * mad_grad, self.noise_floor)

            # DoG
            vals_dog = dog_stack[valid_idx, y, x]
            m_dog = float(np.median(vals_dog))
            mad_dog = float(np.median(np.abs(vals_dog - m_dog)))
            med_dog[y, x] = m_dog
            sig_dog[y, x] = max(1.4826 * mad_dog, self.noise_floor)

        self.median_intensity = med_int
        self.sigma_intensity = sig_int
        self.median_gradient = med_grad
        self.sigma_gradient = sig_grad
        self.median_dog = med_dog
        self.sigma_dog = sig_dog
        self.support_mask = support_mask
        self.valid_counts = valid_counts

        self.metadata = {
            "schema_version": self.SCHEMA_VERSION,
            "baseline_name": "CV_intensity",
            "num_samples": n_samples,
            "input_shape": [h, w],
            "supported_pixels": int(np.count_nonzero(support_mask)),
            "coverage_ratio": float(np.count_nonzero(support_mask) / (h * w)),
            "noise_floor": self.noise_floor,
            "min_support_count": self.min_support_count,
            "default_cue_weights": self.default_cue_weights,
        }
        if metadata:
            self.metadata.update(metadata)

        return self.metadata

    def predict(
        self,
        image_bgr: np.ndarray,
        valid_mask: np.ndarray,
        video_id: Optional[str] = None,
        bottle_id: Optional[int] = None,
        timestamp_ms: Optional[float] = None,
        cue_weights: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Compute anomaly residuals for a single frame.
        """
        if self.median_intensity is None:
            raise RuntimeError("CVReferenceModel has not been fitted or loaded.")

        if image_bgr.shape[:2] != self.median_intensity.shape or valid_mask.shape != self.median_intensity.shape:
            raise ValueError('CV input image/mask resolution differs from fitted reference; reconstruct at fitted size')
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr.copy()
        gray_f = gray.astype(np.float32)

        # 1. Intensity residual (primary cue)
        intensity_res = np.abs(gray_f - self.median_intensity) / self.sigma_intensity

        # 2. Gradient residual
        grad = self._compute_gradient_mag(gray)
        gradient_res = np.abs(grad - self.median_gradient) / self.sigma_gradient

        # 3. DoG residual
        dog = self._compute_dog(gray)
        dog_res = np.abs(dog - self.median_dog) / self.sigma_dog

        # 4. Temporal residual
        temporal_res = np.zeros_like(intensity_res)
        temporal_valid = False
        if (
            self._last_gray is not None
            and video_id == self._last_video_id
            and bottle_id == self._last_bottle_id
            and timestamp_ms is not None
            and self._last_timestamp_ms is not None
        ):
            dt = timestamp_ms - self._last_timestamp_ms
            if 0 < dt <= self.temporal_max_dt_ms:
                inter_mask = cv2.bitwise_and(valid_mask, self._last_mask)
                diff_prev = np.abs(gray_f - self._last_gray)
                temp = diff_prev / self.sigma_intensity
                temporal_res[inter_mask > 0] = temp[inter_mask > 0]
                temporal_valid = True

        # Update temporal state
        self._last_video_id = video_id
        self._last_bottle_id = bottle_id
        self._last_timestamp_ms = timestamp_ms
        self._last_gray = gray_f
        self._last_mask = valid_mask.copy()

        # Enforce valid and support masks
        inspectable_mask = cv2.bitwise_and(valid_mask, self.support_mask)
        invalid = inspectable_mask == 0

        intensity_res[invalid] = 0.0
        gradient_res[invalid] = 0.0
        dog_res[invalid] = 0.0
        temporal_res[invalid] = 0.0

        # Cue weights (default: intensity-only baseline)
        weights = cue_weights if cue_weights is not None else self.default_cue_weights
        w_int = weights.get("intensity", 1.0)
        w_grad = weights.get("gradient", 0.0)
        w_dog = weights.get("dog", 0.0)
        w_temp = weights.get("temporal", 0.0)

        total_weight = w_int + w_grad + w_dog + (w_temp if temporal_valid else 0.0)
        if total_weight > 0:
            anomaly_map = (
                w_int * intensity_res
                + w_grad * gradient_res
                + w_dog * dog_res
                + (w_temp * temporal_res if temporal_valid else 0.0)
            ) / total_weight
        else:
            anomaly_map = intensity_res.copy()

        anomaly_map[invalid] = 0.0

        return {
            "anomaly_map": anomaly_map.astype(np.float32),
            "intensity_residual": intensity_res.astype(np.float32),
            "gradient_residual": gradient_res.astype(np.float32),
            "dog_residual": dog_res.astype(np.float32),
            "temporal_residual": temporal_res.astype(np.float32),
            "inspectable_mask": inspectable_mask,
            "temporal_valid": temporal_valid,
        }

    def save(self, file_path: Union[str, Path]) -> None:
        file_path = Path(file_path)

        def _do_save(tmp_p: Path) -> None:
            np.savez_compressed(
                str(tmp_p),
                median_intensity=self.median_intensity,
                sigma_intensity=self.sigma_intensity,
                median_gradient=self.median_gradient,
                sigma_gradient=self.sigma_gradient,
                median_dog=self.median_dog,
                sigma_dog=self.sigma_dog,
                support_mask=self.support_mask,
                valid_counts=self.valid_counts,
                metadata=json.dumps(self.metadata),
            )

        atomic_save(file_path, _do_save)

    def load(
        self,
        file_path: Union[str, Path],
        expected_hashes: Optional[Dict[str, Any]] = None,
    ) -> None:
        file_path = Path(file_path)
        if not file_path.is_file():
            raise FileNotFoundError(f"CV Reference file not found: {file_path}")

        with np.load(str(file_path)) as data:
            self.median_intensity = data["median_intensity"]
            self.sigma_intensity = data["sigma_intensity"]
            self.median_gradient = data["median_gradient"]
            self.sigma_gradient = data["sigma_gradient"]
            self.median_dog = data["median_dog"]
            self.sigma_dog = data["sigma_dog"]
            self.support_mask = data["support_mask"]
            self.valid_counts = data["valid_counts"]
            meta_str = str(data["metadata"])
            self.metadata = json.loads(meta_str) if meta_str else {}

        if expected_hashes:
            verify_fingerprint(self.metadata, expected_hashes, context="CVReferenceModel")
