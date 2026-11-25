"""
Xuất file trọng số PatchCore (WideResNet-50-2 + Memory Bank + Threshold)
cho cả hai luồng Đáy chai (Cam 1) và Mặt nước (Cam 2), lưu vào thư mục weights/.

Tương thích trực tiếp với PatchCoreAdapter trong demo_app.py và
PatchCoreInference trong scripts/infer_bottle_bottom_video.py.

Chạy trên máy có GPU (hoặc CPU):
    python scripts/export_patchcore_weights.py --coreset-ratio 0.05
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms as T
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = ROOT / "weights"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS])


def crop_roi_with_yolo(frame_bgr: np.ndarray, yolo: YOLO, device: str) -> np.ndarray:
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    res = yolo.predict(rgb, imgsz=640, conf=0.30, device=device, verbose=False)[0]
    if res.masks is not None and len(res.masks.data) > 0:
        best = int(np.argmax(res.boxes.conf.cpu().numpy()))
        mask = cv2.resize(res.masks.data[best].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
        mask_u8 = (mask > 0.5).astype(np.uint8) * 255
        x, y, bw, bh = cv2.boundingRect(mask_u8)
        if bw > 0 and bh > 0:
            masked = cv2.bitwise_and(rgb, rgb, mask=mask_u8)[y : y + bh, x : x + bw]
            if masked.size > 0:
                return cv2.resize(masked, (512, 512), interpolation=cv2.INTER_AREA)
    return cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA)


def greedy_coreset_subsample(patches: torch.Tensor, ratio: float, device: str) -> torch.Tensor:
    """Giảm chiều Memory Bank bằng greedy k-center trên GPU."""
    n = patches.shape[0]
    k = max(64, int(n * ratio))
    if k >= n:
        return patches

    # Giới hạn số lượng ứng viên ban đầu nếu quá lớn để chạy trong vài giây
    if n > 60000:
        perm = torch.randperm(n, device=patches.device)[:60000]
        patches = patches[perm]
        n = patches.shape[0]
        k = max(64, int(n * ratio))

    pts = patches.to(device)
    selected_idx = [int(torch.randint(0, n, (1,)).item())]
    min_dists = torch.cdist(pts, pts[selected_idx[0] : selected_idx[0] + 1]).squeeze(1)

    for _ in range(1, k):
        farthest = int(torch.argmax(min_dists).item())
        selected_idx.append(farthest)
        new_dists = torch.cdist(pts, pts[farthest : farthest + 1]).squeeze(1)
        min_dists = torch.minimum(min_dists, new_dists)

    return pts[selected_idx].cpu()


@torch.inference_mode()
def build_and_save_patchcore(
    name: str,
    normal_dir: Path,
    yolo_path: Path,
    out_path: Path,
    coreset_ratio: float,
    device: str,
) -> None:
    print(f"\n=== Đang xử lý luồng: {name} ===")
    if not yolo_path.exists():
        raise FileNotFoundError(f"Không tìm thấy YOLO weights: {yolo_path}")

    images = collect_images(normal_dir)
    if len(images) < 4:
        raise RuntimeError(f"Thư mục {normal_dir} quá ít ảnh normal ({len(images)} ảnh).")

    # Tách 80% fit memory bank, 20% hiệu chỉnh ngưỡng (tối thiểu 2 ảnh calib)
    split_idx = max(2, int(len(images) * 0.8))
    if split_idx >= len(images):
        split_idx = len(images) - 1
    fit_imgs, calib_imgs = images[:split_idx], images[split_idx:]
    print(f"Tổng ảnh normal: {len(images)} | Fit: {len(fit_imgs)} | Calib: {len(calib_imgs)}")

    yolo = YOLO(str(yolo_path))
    backbone = models.wide_resnet50_2(weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1).to(device).eval()
    features = {}
    backbone.layer2.register_forward_hook(lambda _m, _i, out: features.__setitem__("layer2", out))
    backbone.layer3.register_forward_hook(lambda _m, _i, out: features.__setitem__("layer3", out))
    pool = nn.AvgPool2d(3, stride=1, padding=1)
    preprocess = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def extract_patches(img_path: Path) -> torch.Tensor:
        bgr = cv2.imread(str(img_path))
        crop_rgb = crop_roi_with_yolo(bgr, yolo, device)
        x = preprocess(crop_rgb).unsqueeze(0).to(device)
        features.clear()
        backbone(x)
        f2 = pool(features["layer2"])
        f3 = F.interpolate(pool(features["layer3"]), size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1).permute(0, 2, 3, 1).reshape(-1, 1536).cpu()

    all_patches = [extract_patches(p) for p in fit_imgs]
    patch_tensor = torch.cat(all_patches, dim=0)
    print(f"Tổng patch trích xuất: {patch_tensor.shape[0]} -> Coreset {coreset_ratio*100:.1f}%...")

    memory_bank = greedy_coreset_subsample(patch_tensor, coreset_ratio, device)
    mb_gpu = memory_bank.to(device).float()

    # Hiệu chỉnh ngưỡng trên tập calib normal (quantile 0.99)
    calib_scores: List[float] = []
    for p in calib_imgs:
        patches = extract_patches(p).to(device).float()
        dists = [torch.cdist(chunk, mb_gpu).min(dim=1).values for chunk in patches.split(1024)]
        calib_scores.append(float(torch.cat(dists).max().item()))
    threshold = float(np.quantile(calib_scores, 0.99)) if calib_scores else 3.0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "backbone_name": "wide_resnet50_2",
            "backbone_state_dict": {k: v.cpu() for k, v in backbone.state_dict().items()},
            "memory_bank": memory_bank.cpu(),
            "threshold": threshold,
        },
        out_path,
    )
    mb_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Đã lưu: {out_path} ({mb_mb:.1f} MB) | Memory bank: {tuple(memory_bank.shape)} | Threshold: {threshold:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coreset-ratio", type=float, default=0.05, help="Tỷ lệ coreset (0.01 hoặc 0.05)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    build_and_save_patchcore(
        name="Đáy chai (Camera 1)",
        normal_dir=ROOT / "data" / "bottle_bottom_inspection" / "dataset" / "normal",
        yolo_path=WEIGHTS_DIR / "bottle_bottom_yolov8n_seg.pt",
        out_path=WEIGHTS_DIR / "bottle_bottom_patchcore.pt",
        coreset_ratio=args.coreset_ratio,
        device=args.device,
    )

    build_and_save_patchcore(
        name="Mặt nước (Camera 2)",
        normal_dir=ROOT / "data" / "conveyor_belt_inspection" / "angled_view" / "normal",
        yolo_path=WEIGHTS_DIR / "water_surface_yolov8n_seg.pt",
        out_path=WEIGHTS_DIR / "water_surface_patchcore.pt",
        coreset_ratio=args.coreset_ratio,
        device=args.device,
    )


if __name__ == "__main__":
    main()
