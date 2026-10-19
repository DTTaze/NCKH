"""
Phase 2 Canonical Liquid Dataset Loader.

Supports PyTorch and NumPy workflows for training and evaluation.
Handles Unicode Windows paths, mask masking, and weight loading.
"""

from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from ..phase1.adapter import read_image, read_mask


class CanonicalLiquidDataset(Dataset):
    """
    Dataset for canonical liquid ROI samples adhering to Phase 2 manifest contract.
    """

    def __init__(
        self,
        records: List[Dict[str, Any]],
        base_dir: Union[str, Path],
        transform: Optional[Callable[[np.ndarray], torch.Tensor]] = None,
        use_weight: bool = False,
        fill_outside_mask: int = 0,
        sample_ids_filter: Optional[set[str]] = None,
    ):
        self.base_dir = Path(base_dir)
        self.transform = transform
        self.use_weight = use_weight
        self.fill_outside_mask = fill_outside_mask

        if sample_ids_filter is not None:
            self.records = [r for r in records if r["sample_id"] in sample_ids_filter]
        else:
            self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        roi_path = self.base_dir / rec["roi_path"]
        mask_path = self.base_dir / rec["valid_mask_path"]
        weight_path = self.base_dir / rec["weight_path"]

        # Read ROI image (BGR uint8) and mask (binary uint8)
        image_bgr = read_image(roi_path)
        valid_mask = read_mask(mask_path)

        # Enforce outside mask fill
        if self.fill_outside_mask is not None:
            mask_inv = valid_mask == 0
            image_bgr[mask_inv] = self.fill_outside_mask

        # Read weight mask if requested
        weight = None
        if self.use_weight and weight_path.is_file():
            with np.load(str(weight_path)) as npz:
                weight = npz["weight"].astype(np.float32)

        sample: Dict[str, Any] = {
            "image": image_bgr,
            "mask": valid_mask,
            "weight": weight,
            "sample_id": rec["sample_id"],
            "video_id": rec["video_id"],
            "bottle_id": rec["bottle_id"],
            "frame_idx": rec["frame_idx"],
            "timestamp_ms": rec["timestamp_ms"],
            "category": rec["category"],
            "label": rec["label"],
            "label_status": rec["label_status"],
            "split": rec["split"],
        }

        if self.transform is not None:
            # Transform expects RGB
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            sample["tensor"] = self.transform(image_rgb)

        return sample


def collate_canonical_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Collate function for PyTorch DataLoader.
    Stacks tensors if present, otherwise keeps lists for metadata and arrays.
    """
    collated: Dict[str, Any] = {}
    keys = batch[0].keys()

    for k in keys:
        values = [item[k] for item in batch]
        if k == "tensor" and isinstance(values[0], torch.Tensor):
            collated[k] = torch.stack(values)
        elif k == "image" and isinstance(values[0], np.ndarray):
            collated[k] = np.stack(values)
        elif k == "mask" and isinstance(values[0], np.ndarray):
            collated[k] = np.stack(values)
        else:
            collated[k] = values

    return collated
