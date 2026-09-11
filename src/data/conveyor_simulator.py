"""
Bộ sinh dữ liệu và mô phỏng băng chuyền chai nước (Conveyor Simulator).
Dùng để kiểm thử, đánh giá và minh họa quy trình kiểm định trực quan khi chưa kết nối camera băng tải thực tế.
"""

import sys
from pathlib import Path
from typing import Generator, List, Optional, Tuple, Union

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import cv2
import numpy as np


class ConveyorSimulator:
    """
    Mô phỏng camera giám sát băng chuyền nhà máy đóng chai nước:
    - Băng chuyền chuyển động tịnh tiến liên tục (mặc định từ trái sang phải).
    - Các chai nước không nhãn mác (chai sạch hoặc chai có dị vật) xuất hiện nối tiếp nhau.
    - Cho phép nạp video chai nước thực tế cắt ghép hoặc tạo mô phỏng đồ họa.
    """

    def __init__(
        self,
        frame_width: int = 1280,
        frame_height: int = 720,
        fps: int = 30,
        belt_speed_px_per_frame: float = 6.0,
        bottle_spacing_px: int = 420,
        bottle_size: Tuple[int, int] = (160, 520),  # (width, height) trên khung hình camera
    ):
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.fps = fps
        self.belt_speed = belt_speed_px_per_frame
        self.bottle_spacing = bottle_spacing_px
        self.bottle_size = bottle_size

        self.conveyor_y_bottom = frame_height - 60
        self.conveyor_y_top = self.conveyor_y_bottom - bottle_size[1] - 40

    def create_conveyor_background(self, frame_idx: int) -> np.ndarray:
        """Tạo nền băng chuyền công nghiệp với vân băng tải chuyển động."""
        bg = np.full((self.frame_height, self.frame_width, 3), (210, 215, 220), dtype=np.uint8)

        # Vẽ vùng băng chuyền phía dưới
        belt_top = self.conveyor_y_bottom - 10
        belt_bottom = self.frame_height - 20
        cv2.rectangle(bg, (0, belt_top), (self.frame_width, belt_bottom), (50, 50, 55), -1)

        # Các rãnh băng tải chuyển động theo belt_speed
        shift = int((frame_idx * self.belt_speed) % 40)
        for x in range(-40 + shift, self.frame_width + 40, 40):
            cv2.line(bg, (x, belt_top), (x, belt_bottom), (70, 70, 75), 2)

        # Ray dẫn hướng phía sau chai (màu kim loại inox)
        rail_y = self.conveyor_y_top + 180
        cv2.rectangle(bg, (0, rail_y), (self.frame_width, rail_y + 12), (170, 175, 180), -1)
        cv2.line(bg, (0, rail_y), (self.frame_width, rail_y), (200, 205, 210), 1)

        # Ray dẫn hướng phía dưới
        rail_y2 = self.conveyor_y_bottom - 25
        cv2.rectangle(bg, (0, rail_y2), (self.frame_width, rail_y2 + 10), (170, 175, 180), -1)

        # Vạch phân chia khu vực kiểm định (Inspection Zone) mờ trên nền
        zone_x1 = int(self.frame_width * 0.25)
        zone_x2 = int(self.frame_width * 0.75)
        cv2.line(bg, (zone_x1, 0), (zone_x1, self.frame_height), (190, 190, 190), 1)
        cv2.line(bg, (zone_x2, 0), (zone_x2, self.frame_height), (190, 190, 190), 1)

        return bg

    def render_bottle_sprite(
        self,
        bottle_type: str = "normal",  # 'normal' hoặc 'anomaly'
        internal_frame_idx: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Vẽ sprite chai nước trong suốt (không nhãn mác) kèm chất lỏng và dị vật bên trong.
        Returns:
            (bottle_bgr, alpha_mask): ảnh màu và mặt nạ trong suốt
        """
        bw, bh = self.bottle_size
        sprite = np.zeros((bh, bw, 3), dtype=np.uint8)
        alpha = np.zeros((bh, bw), dtype=np.uint8)

        # Kích thước các bộ phận: Nắp chai (top 8%), Cổ chai (12%), Thân chai (72%), Đáy (8%)
        cap_h = int(bh * 0.08)
        neck_h = int(bh * 0.12)
        neck_w = int(bw * 0.35)
        body_h = int(bh * 0.72)
        neck_x = (bw - neck_w) // 2

        # 1. Vẽ nắp chai (màu xanh dương đặc trưng của nắp chai nước khoáng)
        cv2.rectangle(sprite, (neck_x + 2, 5), (neck_x + neck_w - 2, cap_h), (180, 80, 20), -1)
        cv2.rectangle(alpha, (neck_x + 2, 5), (neck_x + neck_w - 2, cap_h), 255, -1)

        # 2. Vẽ cổ chai và thân chai trong suốt
        pts_bottle = np.array([
            [neck_x + 4, cap_h],
            [neck_x + neck_w - 4, cap_h],
            [bw - 6, cap_h + neck_h],
            [bw - 4, bh - 8],
            [4, bh - 8],
            [6, cap_h + neck_h],
        ], dtype=np.int32)

        # Tô màu nước trong suốt (nước có ánh xanh nhạt)
        cv2.fillPoly(sprite, [pts_bottle], (235, 230, 220))
        cv2.fillPoly(alpha, [pts_bottle], 210)

        # Vẽ viền ngoài vỏ chai
        cv2.polylines(sprite, [pts_bottle], True, (160, 155, 150), 2)

        # Vệt lóa sáng Specular Glare dọc theo thân chai (do ánh sáng đèn xưởng)
        glare_x = int(bw * 0.28)
        cv2.line(
            sprite,
            (glare_x, cap_h + neck_h + 10),
            (glare_x, bh - 30),
            (255, 255, 255),
            3,
        )

        # 3. Thêm chi tiết bên trong chai:
        if bottle_type == "normal":
            # Chai sạch: có thể có bọt khí nhỏ nổi lên trên (vy < 0)
            t = internal_frame_idx
            b_y = int((bh - 40 - (t * 4) % (bh - 100)))
            b_x = int(bw * 0.55 + np.sin(t * 0.2) * 5)
            cv2.circle(sprite, (b_x, b_y), 4, (255, 255, 255), -1)
            cv2.circle(sprite, (b_x, b_y), 4, (120, 120, 120), 1)
        elif bottle_type == "anomaly":
            # Chai lỗi chứa dị vật: dị vật lơ lửng chuyển động hỗn loạn hoặc chìm xuống
            t = internal_frame_idx
            # Dị vật màu sẫm đen / nâu, diện tích rõ ràng
            d_x = int(bw * 0.45 + np.sin(t * 0.3) * 18)
            d_y = int(bh * 0.40 + np.cos(t * 0.2) * 25 + (t * 1.2) % 40)
            # Vẽ mảnh dị vật góc cạnh
            pts_foreign = np.array([
                [d_x - 5, d_y - 4],
                [d_x + 6, d_y - 2],
                [d_x + 4, d_y + 5],
                [d_x - 3, d_y + 4],
            ], dtype=np.int32)
            cv2.fillPoly(sprite, [pts_foreign], (30, 25, 25))
            # Hạt nhỏ thứ hai
            cv2.circle(sprite, (d_x + 10, d_y - 12), 3, (15, 15, 20), -1)

        return sprite, alpha

    def generate_conveyor_video(
        self,
        num_frames: int = 240,
        bottles_sequence: Optional[List[str]] = None,
        output_path: Optional[Union[str, Path]] = None,
    ) -> List[np.ndarray]:
        """
        Tạo chuỗi khung hình video mô phỏng băng chuyền.

        Args:
            num_frames: Số lượng frame cần tạo
            bottles_sequence: Danh sách loại chai ['normal', 'anomaly', 'normal', ...]
            output_path: Nếu có, ghi video MP4 ra đường dẫn này.
        """
        if bottles_sequence is None:
            bottles_sequence = ["normal", "anomaly", "normal", "anomaly"]

        frames: List[np.ndarray] = []

        # Khởi tạo video writer nếu cần
        writer = None
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(output_path), fourcc, self.fps, (self.frame_width, self.frame_height))

        # Tính toán vị trí các chai
        # Chai k bắt đầu từ x_start_k = -k * bottle_spacing
        num_bottles = len(bottles_sequence)
        bottle_start_x = [-k * self.bottle_spacing for k in range(num_bottles)]
        bw, bh = self.bottle_size
        y_pos = self.conveyor_y_bottom - bh

        for f_idx in range(num_frames):
            bg = self.create_conveyor_background(f_idx)

            for b_idx, b_type in enumerate(bottles_sequence):
                # Tọa độ X hiện tại của chai
                curr_x = int(bottle_start_x[b_idx] + f_idx * self.belt_speed)

                # Chỉ vẽ nếu chai nằm trong hoặc chớm vào màn hình
                if -bw < curr_x < self.frame_width + bw:
                    sprite, alpha = self.render_bottle_sprite(
                        bottle_type=b_type, internal_frame_idx=f_idx
                    )

                    # Ghép sprite lên background với alpha blending
                    x1 = max(0, curr_x)
                    y1 = max(0, y_pos)
                    x2 = min(self.frame_width, curr_x + bw)
                    y2 = min(self.frame_height, y_pos + bh)

                    sx1 = x1 - curr_x
                    sy1 = y1 - y_pos
                    sx2 = sx1 + (x2 - x1)
                    sy2 = sy1 + (y2 - y1)

                    if x2 > x1 and y2 > y1:
                        sub_alpha = alpha[sy1:sy2, sx1:sx2, np.newaxis] / 255.0
                        sub_sprite = sprite[sy1:sy2, sx1:sx2]
                        bg[y1:y2, x1:x2] = (
                            bg[y1:y2, x1:x2] * (1.0 - sub_alpha) + sub_sprite * sub_alpha
                        ).astype(np.uint8)

            frames.append(bg)
            if writer is not None:
                writer.write(bg)

        if writer is not None:
            writer.release()

        return frames
