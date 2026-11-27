"""Run the notebook's YOLO-seg + PatchCore pipeline on frames from a video."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms as T
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO = ROOT / "dataset" / "Đáy" / "IMG_1392.MOV"


class PatchCoreInference:
    def __init__(self, checkpoint, device):
        if checkpoint.get("backbone_name") != "wide_resnet50_2":
            raise ValueError("Checkpoint phải dùng backbone wide_resnet50_2 của notebook.")
        self.device = device
        self.backbone = models.wide_resnet50_2(weights=None).to(device).eval()
        self.backbone.load_state_dict(checkpoint["backbone_state_dict"])
        self.memory_bank = checkpoint["memory_bank"].to(device).float()
        if self.memory_bank.ndim != 2 or self.memory_bank.shape[1] != 1536:
            raise ValueError("Memory bank không khớp với backbone của notebook.")
        self.features = {}
        self.backbone.layer2.register_forward_hook(
            lambda _module, _inp, out: self.features.__setitem__("layer2", out)
        )
        self.backbone.layer3.register_forward_hook(
            lambda _module, _inp, out: self.features.__setitem__("layer3", out)
        )
        self.pool = nn.AvgPool2d(3, stride=1, padding=1)
        self.preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.threshold = float(checkpoint["threshold"])

    @torch.inference_mode()
    def predict(self, crop_rgb):
        x = self.preprocess(crop_rgb).unsqueeze(0).to(self.device)
        self.features.clear()
        self.backbone(x)
        f2 = self.pool(self.features["layer2"])
        f3 = self.pool(self.features["layer3"])
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        patches = torch.cat([f2, f3], dim=1).permute(0, 2, 3, 1).reshape(-1, 1536)
        distances = []
        for chunk in patches.split(1024):
            distances.append(torch.cdist(chunk, self.memory_bank).min(dim=1).values)
        score_map = torch.cat(distances).view(1, 1, *f2.shape[-2:])
        score_map = F.interpolate(score_map, size=(224, 224), mode="bilinear", align_corners=False)
        anomaly_map = score_map[0, 0].cpu().numpy()
        score = float(anomaly_map.max())  # Notebook scores before Gaussian smoothing.
        heatmap = cv2.GaussianBlur(anomaly_map, (0, 0), sigmaX=4, sigmaY=4)
        return score, heatmap


def crop_bottom(frame_bgr, yolo, device):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    result = yolo.predict(rgb, imgsz=640, conf=0.35, device=device, verbose=False)[0]
    if result.masks is None or len(result.masks.data) == 0:
        return None
    confidences = result.boxes.conf.cpu().numpy()
    best = int(np.argmax(confidences))
    mask = result.masks.data[best].cpu().numpy()
    mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = (mask > 0.5).astype(np.uint8) * 255
    x, y, bw, bh = cv2.boundingRect(mask)
    if bw == 0 or bh == 0:
        return None
    cx, cy = x + bw // 2, y + bh // 2
    half = int(max(bw, bh) * 0.5 * 0.98)
    x1, y1, x2, y2 = max(0, cx-half), max(0, cy-half), min(width, cx+half), min(height, cy+half)
    crop = cv2.bitwise_and(rgb, rgb, mask=mask)[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_AREA)
    return crop, (x1, y1, x2, y2), float(confidences[best])


def save_visuals(output_dir, frame_index, frame, crop_rgb, bbox, score, threshold, heatmap):
    verdict = "foreign_object" if score >= threshold else "normal"
    name = f"frame_{frame_index:06d}"
    crop_bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_dir / verdict / f"{name}.jpg"), crop_bgr)
    heat = cv2.normalize(heatmap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat = cv2.applyColorMap(cv2.resize(heat, (512, 512)), cv2.COLORMAP_JET)
    cv2.imwrite(str(output_dir / "heatmaps" / f"{name}.jpg"), cv2.addWeighted(crop_bgr, 0.6, heat, 0.4, 0))
    display = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = bbox
    sx, sy = display.shape[1] / frame.shape[1], display.shape[0] / frame.shape[0]
    color = (0, 0, 255) if verdict == "foreign_object" else (0, 180, 0)
    cv2.rectangle(display, (int(x1*sx), int(y1*sy)), (int(x2*sx), int(y2*sy)), color, 2)
    cv2.putText(display, f"{verdict} score={score:.3f} tau={threshold:.3f}",
                (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
    cv2.imwrite(str(output_dir / "frames" / f"{name}.jpg"), display)
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--yolo", type=Path, required=True,
                        help="bottle_bottom_yolov8n_seg.pt trong output notebook")
    parser.add_argument("--patchcore", type=Path, required=True,
                        help="checkpoint xuất từ patchcore_detector trong phiên notebook")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "bottom_1392")
    parser.add_argument("--stride", type=int, default=10,
                        help="Lấy mỗi N frame; dùng 1 để xử lý toàn bộ 188 frame")
    args = parser.parse_args()
    if args.stride < 1:
        parser.error("--stride phải >= 1")
    for path in (args.video, args.yolo, args.patchcore):
        if not path.is_file():
            parser.error(f"Không tìm thấy: {path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.patchcore, map_location="cpu", weights_only=True)
    if "threshold" not in checkpoint:
        parser.error("Checkpoint thiếu threshold; hãy xuất theo hướng dẫn.")
    model = PatchCoreInference(checkpoint, device)
    yolo = YOLO(str(args.yolo))
    for directory in ("normal", "foreign_object", "heatmaps", "frames"):
        (args.out / directory).mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        raise RuntimeError(f"Không mở được video: {args.video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = 0
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "seconds", "status", "score", "threshold", "yolo_conf", "bbox"])
        writer.writeheader()
        index = 0
        try:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if index % args.stride == 0:
                    result = crop_bottom(frame, yolo, str(device))
                    row = {"frame": index, "seconds": round(index / fps, 3) if fps > 0 else "",
                           "threshold": model.threshold}
                    if result is None:
                        row.update(status="no_bottom_detected", score="", yolo_conf="", bbox="")
                    else:
                        crop, bbox, confidence = result
                        score, heatmap = model.predict(crop)
                        verdict = save_visuals(args.out, index, frame, crop, bbox, score, model.threshold, heatmap)
                        row.update(status=verdict, score=round(score, 6),
                                   yolo_conf=round(confidence, 6), bbox=str(bbox))
                    writer.writerow(row)
                    count += 1
                    print(f"frame {index}: {row['status']} score={row['score']}", flush=True)
                index += 1
        finally:
            capture.release()
    print(f"Đã xử lý {count} frame. Kết quả: {args.out}")


if __name__ == "__main__":
    main()
