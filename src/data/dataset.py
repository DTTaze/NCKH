"""
Dataset classes cho mô hình phát hiện bất thường ảnh tĩnh và video spatio-temporal.
"""

import os
import glob
import cv2
try:
    import torch
    from torch.utils.data import Dataset
except ImportError:
    torch = None
    Dataset = object
from PIL import Image

class WaterBottleDataset(Dataset):
    """
    Dataset ảnh tĩnh phục vụ mô hình Baseline Anomaly Detection.
    Hỗ trợ đọc thư mục picture/ (ảnh bình thường và ảnh có dị vật nếu có nhãn).
    """
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = []
        self.labels = []

        valid_extensions = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.JPG", "*.PNG")
        for ext in valid_extensions:
            self.image_paths.extend(glob.glob(os.path.join(root_dir, "**", ext), recursive=True))

        for path in self.image_paths:
            # Quy ước nhãn: nếu thư mục chứa từ khóa anomaly hoặc dị vật -> 1, ngược lại -> 0
            if "anomaly" in path.lower() or "divat" in path.lower():
                self.labels.append(1)
            else:
                self.labels.append(0)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert("RGB")
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label, img_path


class VideoClipDataset(Dataset):
    """
    Dataset trích xuất các chuỗi clip ngắn (T frames) từ danh sách video để huấn luyện 3D-CNN.
    """
    def __init__(self, video_dir, clip_len=16, frame_interval=2, transform=None):
        self.video_dir = video_dir
        self.clip_len = clip_len
        self.frame_interval = frame_interval
        self.transform = transform
        self.video_paths = []

        for ext in ("*.mp4", "*.avi", "*.mov", "*.MOV", "*.MP4"):
            self.video_paths.extend(glob.glob(os.path.join(video_dir, "**", ext), recursive=True))

    def __len__(self):
        return len(self.video_paths)

    def __getitem__(self, idx):
        video_path = self.video_paths[idx]
        cap = cv2.VideoCapture(video_path)
        frames = []

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % self.frame_interval == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                if self.transform:
                    img = self.transform(img)
                frames.append(img)
            frame_count += 1
            if len(frames) >= self.clip_len:
                break
        cap.release()

        # Đệm thêm nếu video ngắn hơn clip_len
        while len(frames) < self.clip_len:
            if len(frames) > 0:
                frames.append(frames[-1])
            else:
                empty = torch.zeros(3, 224, 224)
                frames.append(empty)

        # Tensor shape: C x T x H x W
        clip_tensor = torch.stack(frames, dim=1)
        label = 1 if "anomaly" in video_path.lower() or "divat" in video_path.lower() else 0
        return clip_tensor, label, video_path
