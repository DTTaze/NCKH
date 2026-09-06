"""
Trực quan hóa dữ liệu nghiên cứu khoa học: Đồ thị chuyển động 300 DPI, HUD render trên video.
"""

import cv2
import matplotlib.pyplot as plt
import numpy as np

def render_hud_frame(frame, box, centroid, speed_mm_s, frame_idx, trail=None):
    """
    Vẽ bounding box huỳnh quang, vệt chuyển động và bảng điều khiển HUD lên frame.
    """
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    # Vẽ trail
    if trail and len(trail) > 1:
        for i in range(1, len(trail)):
            if trail[i - 1] is None or trail[i] is None:
                continue
            thickness = int(np.sqrt(64 / float(len(trail) - i + 1)) * 1.5)
            cv2.line(canvas, trail[i - 1], trail[i], (0, 255, 255), thickness)

    # Vẽ Bounding Box & Centroid
    if box is not None:
        bx, by, bw, bh = box
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)
        if centroid is not None:
            cv2.circle(canvas, centroid, 4, (0, 0, 255), -1)

    # Bảng HUD góc trái trên
    overlay = canvas.copy()
    cv2.rectangle(overlay, (10, 10), (320, 95), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.7, canvas, 0.3, 0, canvas)

    cv2.putText(canvas, f"Frame: {frame_idx:04d}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(canvas, f"Speed: {speed_mm_s:.2f} mm/s", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    status = "DETECTED" if box is not None else "SEARCHING"
    status_color = (0, 255, 0) if box is not None else (0, 165, 255)
    cv2.putText(canvas, f"Status: {status}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)

    return canvas

def plot_trajectory_and_speed(df_trajectory, save_path=None):
    """
    Vẽ biểu đồ phân tích chuyển động chất lượng cao 300 DPI phục vụ bài báo/báo cáo NCKH.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=300)

    # Đồ thị 1: Quỹ đạo 2D (X vs Y)
    valid = df_trajectory.dropna(subset=['centroid_x', 'centroid_y'])
    if not valid.empty:
        axes[0].plot(valid['centroid_x'], valid['centroid_y'], color='crimson', marker='o', markersize=2, alpha=0.7)
        axes[0].scatter(valid['centroid_x'].iloc[0], valid['centroid_y'].iloc[0], color='green', s=60, label='Start')
        axes[0].scatter(valid['centroid_x'].iloc[-1], valid['centroid_y'].iloc[-1], color='black', s=60, label='End')
    axes[0].set_title("Quỹ đạo Chuyển động 2D Dị vật (Pixels)", fontsize=11, fontweight='bold')
    axes[0].set_xlabel("Tọa độ X")
    axes[0].set_ylabel("Tọa độ Y (Lộn ngược theo ảnh)")
    axes[0].invert_yaxis()
    axes[0].grid(True, linestyle='--', alpha=0.5)
    axes[0].legend()

    # Đồ thị 2: Vận tốc tức thời theo thời gian
    axes[1].plot(df_trajectory['frame_idx'], df_trajectory['speed_mm_s'], color='royalblue', linewidth=1.5)
    axes[1].set_title("Vận tốc Tức thời theo Thời gian (mm/s)", fontsize=11, fontweight='bold')
    axes[1].set_xlabel("Frame Index")
    axes[1].set_ylabel("Vận tốc (mm/s)")
    axes[1].grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()
