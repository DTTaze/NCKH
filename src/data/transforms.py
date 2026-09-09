"""
Định nghĩa các phép biến đổi hình ảnh và video augmentation chuẩn hóa.
"""

try:
    import torchvision.transforms as T
except ImportError:
    T = None

def get_image_transforms(image_size=(224, 224), is_training=False):
    """
    Trả về bộ transform cho ảnh tĩnh.
    """
    if is_training:
        return T.Compose([
            T.Resize(image_size),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.1, contrast=0.1),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        return T.Compose([
            T.Resize(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

def get_video_transforms(image_size=(224, 224), is_training=False):
    """
    Bộ transform áp dụng cho chuỗi tensor frame video (C x T x H x W).
    """
    return get_image_transforms(image_size=image_size, is_training=is_training)
