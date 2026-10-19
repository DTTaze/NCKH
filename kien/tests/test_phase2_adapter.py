"""
Tests for Phase 1 adapter and preprocessing functions.
"""

import math
from pathlib import Path
import cv2
import numpy as np
import pytest

from src.phase1.adapter import (
    PreprocessConfig,
    create_liquid_masks,
    read_image,
    read_mask,
    shortest_angle_delta,
    wrap_angle_90,
    write_image,
)


def test_preprocess_config_hash():
    cfg1 = PreprocessConfig()
    cfg2 = PreprocessConfig()
    assert cfg1.config_hash() == cfg2.config_hash()

    cfg3 = PreprocessConfig(process_scale=0.5)
    assert cfg1.config_hash() != cfg3.config_hash()


def test_wrap_angle_and_shortest_delta():
    assert wrap_angle_90(0.0) == 0.0
    assert wrap_angle_90(90.0) == -90.0
    assert wrap_angle_90(180.0) == 0.0
    assert wrap_angle_90(-95.0) == 85.0

    assert shortest_angle_delta(10.0, 5.0) == 5.0
    assert shortest_angle_delta(85.0, -85.0) == -10.0


def test_create_liquid_masks():
    cfg = PreprocessConfig()
    bottle_mask = np.zeros((512, 256), dtype=np.uint8)
    # Draw bottle body
    bottle_mask[100:480, 40:216] = 255

    valid_mask, weight_mask, body_mask, valid_ratio = create_liquid_masks(bottle_mask, 150, cfg)

    assert valid_mask.shape == (512, 256)
    assert weight_mask.shape == (512, 256)
    assert weight_mask.dtype == np.float32
    assert np.all((weight_mask >= 0.0) & (weight_mask <= 1.0))
    # Outside valid mask must have weight == 0
    assert np.all(weight_mask[valid_mask == 0] == 0.0)
    assert valid_ratio > 0.0


def test_unicode_image_read_write(tmp_path: Path):
    unicode_dir = tmp_path / "thư_mục_chứa_dấu"
    unicode_dir.mkdir(parents=True, exist_ok=True)
    img_path = unicode_dir / "ảnh_chai_nước.png"

    sample_img = np.random.randint(0, 256, (100, 100, 3), dtype=np.uint8)
    write_image(img_path, sample_img)
    assert img_path.is_file()

    loaded = read_image(img_path)
    assert np.array_equal(sample_img, loaded)
