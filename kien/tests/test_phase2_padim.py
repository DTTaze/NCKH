"""
Tests for MaskAwarePaDiM fit, save, load, tolerance check, and mask awareness.
"""

from pathlib import Path
import numpy as np
import pytest
import torch

from src.phase2.padim_adapter import MaskAwarePaDiM


def test_cuda_accepts_compatible_older_minor_architecture(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 9))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80", "sm_86", "sm_90"])
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: torch.zeros(1))

    assert MaskAwarePaDiM._resolve_device("cuda") == torch.device("cuda")


def test_explicit_cuda_request_rejects_unsupported_torch_build(monkeypatch):
    assert MaskAwarePaDiM._resolve_device("cpu").type == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "RTX 5060")
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_90"])
    with pytest.raises(RuntimeError, match="sm_120"):
        MaskAwarePaDiM._resolve_device("cuda")


def test_padim_fit_save_load_tolerance(tmp_path: Path):
    # Use smaller input size (128, 64) and small d_dim (20) for fast unit testing
    img_size = (128, 64)
    d_dim = 20
    n_samples = 4

    images = []
    masks = []
    h, w = 128, 64
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:108, 10:54] = 255

    for _ in range(n_samples):
        img = np.random.randint(50, 150, (h, w, 3), dtype=np.uint8)
        img[mask == 0] = 0
        images.append(img)
        masks.append(mask)

    model = MaskAwarePaDiM(
        d_dim=d_dim,
        img_size=img_size,
        device="cpu",
        random_seed=42,
        epsilon=0.05,
    )

    meta = model.fit(images, masks, batch_size=2)
    assert meta["d_dim"] == d_dim
    assert meta["supported_patches"] > 0

    # Save to disk
    save_path = tmp_path / "padim_test.pt"
    model.save(save_path)
    assert save_path.is_file()

    # Predict before saving
    pred_orig = model.predict(images[0], masks[0])

    # Reload model
    reloaded = MaskAwarePaDiM(
        d_dim=d_dim,
        img_size=img_size,
        device="cpu",
        random_seed=42,
    )
    reloaded.load(save_path)
    pred_reloaded = reloaded.predict(images[0], masks[0])

    # Test numerical tolerance (< 1e-4)
    max_diff = float(np.max(np.abs(pred_orig["anomaly_map"] - pred_reloaded["anomaly_map"])))
    assert max_diff < 1e-4, f"Tolerance exceeded: {max_diff}"

    # Verify zero outside inspectable mask
    assert np.all(pred_orig["anomaly_map"][pred_orig["inspectable_mask"] == 0] == 0.0)
