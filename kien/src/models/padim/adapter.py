"""
Thin benchmark adapter bridging the locked Phase 2 `MaskAwarePaDiM`
into the unified frame-level anomaly benchmark contract (`src.models.padim.adapter`).

Does NOT re-implement PaDiM fitting; strictly reuses `src.phase2.padim_adapter.MaskAwarePaDiM`
and the existing Phase 2 checkpoint (`output/phase2_baselines/<run_id>/artifacts/padim_stats.pt`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from src.benchmark.protocol import verify_provenance_hashes
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.provenance import compute_sha256_file


class PaDiMBenchmarkAdapter:
    """
    Thin bridge around `MaskAwarePaDiM` conforming to the `src.benchmark` detector contract.
    """

    MODEL_NAME = "PaDiM"

    def __init__(
        self,
        device: str = "cpu",
        img_size: Tuple[int, int] = (512, 256),
    ):
        self.model = MaskAwarePaDiM(device=device, img_size=img_size)
        self.device = self.model.device
        self.img_size = self.model.img_size
        self.checkpoint_path: Optional[Path] = None
        self.checkpoint_sha256: Optional[str] = None
        self.metadata: Dict[str, Any] = {}

    def load(
        self,
        checkpoint_path: Union[str, Path],
        expected_hashes: Optional[Dict[str, Any]] = None,
        expected_img_size: Optional[Tuple[int, int]] = (512, 256),
    ) -> Dict[str, Any]:
        ckpt_p = Path(checkpoint_path).resolve()
        self.model.load(
            ckpt_p,
            expected_hashes=expected_hashes,
            expected_img_size=expected_img_size,
        )
        if expected_hashes is not None:
            verify_provenance_hashes(
                self.model.metadata,
                expected_hashes,
                context="PaDiMBenchmarkAdapter",
            )
        self.checkpoint_path = ckpt_p
        self.checkpoint_sha256 = compute_sha256_file(ckpt_p)
        self.img_size = self.model.img_size
        self.metadata = dict(self.model.metadata)
        return self.metadata

    def predict(
        self,
        image_bgr: np.ndarray,
        valid_mask: np.ndarray,
    ) -> Dict[str, Any]:
        return self.model.predict(image_bgr, valid_mask)
