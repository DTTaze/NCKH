"""
Pipeline đánh giá mô hình Kinematic Optical Flow & Frame Difference Anomaly Detection.

Thực thi trên tập kiểm thử (Test Split) hoặc Validation Split:
- Đọc Registered frames của từng chai nước.
- Chạy phát hiện dị vật, lọc bóng bọt khí (bubbles) và lóa sáng (reflection).
- In kết quả từng chai theo đúng định dạng yêu cầu.
- Tính toán và hiển thị các chỉ số: Accuracy, Precision, Recall, F1-Score, Specificity, ROC-AUC.
"""

import argparse
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Đảm bảo thư mục gốc dự án nằm trong sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.crop_loader import read_registered_frames
from src.models.kinematic_detector import KinematicOpticalFlowDetector


def run_evaluation(
    split: str = "test",
    split_metadata_path: str = "data/stationary_swirl/splits/split_metadata.csv",
    crop_root: str = "data/stationary_swirl/annotations/crop_regions",
    max_frames: int = 150,
    frame_step: int = 2,
    output_csv: str = "experiments/results/metrics/kinematics/kinematic_test_metrics.csv",
):
    metadata_path = Path(split_metadata_path)
    if not metadata_path.exists():
        fallback_path = Path("dataset/split_metadata.csv")
        if fallback_path.exists():
            metadata_path = fallback_path
        else:
            raise FileNotFoundError(f"Không tìm thấy metadata tại {metadata_path}")

    df = pd.read_csv(metadata_path)
    split_df = df[df["split"] == split].copy().reset_index(drop=True)

    if len(split_df) == 0:
        raise ValueError(f"Không tìm thấy video nào trong split '{split}'")

    print(f"\n=======================================================")
    print(f"   BẮT ĐẦU ĐÁNH GIÁ PIPELINE TRÊN TẬP: {split.upper()} ({len(split_df)} VIDEOS)")
    print(f"=======================================================\n")

    detector = KinematicOpticalFlowDetector(
        flow_thresh=0.8,
        diff_thresh=12,
        min_blob_area=15,
        max_blob_area=5000,
        glare_saturation_thresh=245,
        bubble_vy_thresh=-0.5,
        bubble_circularity_thresh=0.65,
        min_track_length=4,
        ignore_top_ratio=0.10,
    )

    results = []
    y_true = []
    y_pred = []
    scores = []

    for idx, row in split_df.iterrows():
        video_filename = row["file_name"]
        ground_truth_label = row["label"]  # 'normal' hoặc 'anomaly'
        case_id = row["case_id"]
        lighting = row.get("lighting", "unknown")
        obj_type = row.get("object_type", "none")

        # Đường dẫn file video trong dataset split
        folder_label = "normal" if ground_truth_label == "normal" else "abnormal"
        video_path = Path("dataset") / split / folder_label / video_filename

        # Đọc chuỗi frames đã đăng ký không gian qua crop_regions
        try:
            frames, roi_info = read_registered_frames(
                video_path=video_path,
                crop_root=crop_root,
                max_frames=max_frames,
                start_frame=15,
                frame_step=frame_step,
            )
        except Exception as e:
            print(f"[CẢNH BÁO] Không thể đọc video {video_filename}: {e}")
            continue

        # Chạy suy luận qua mô hình động học
        decision = detector.process_video_frames(frames)

        pred_label = decision["prediction"]  # 'NORMAL' hoặc 'ABNORMAL'
        pred_score = decision["score"]
        cand = decision["candidate"]

        # Định dạng xuất kết quả cho từng chai theo đúng yêu cầu người dùng
        print(f"--- Video: {video_filename} (GT: {ground_truth_label.upper()}, Case: {case_id}, Lighting: {lighting}) ---", flush=True)
        print("Bottle:", flush=True)
        print(f"    {pred_label}", flush=True)
        print(flush=True)
        print("Score:", flush=True)
        print(f"    {pred_score:.2f}", flush=True)
        print(flush=True)
        print("Candidate:", flush=True)
        print(f"    x={cand['x']}", flush=True)
        print(f"    y={cand['y']}", flush=True)
        print(f"    w={cand['w']}", flush=True)
        print(f"    h={cand['h']}", flush=True)
        print(flush=True)

        is_gt_abnormal = 1 if ground_truth_label == "anomaly" else 0
        is_pred_abnormal = 1 if pred_label == "ABNORMAL" else 0

        y_true.append(is_gt_abnormal)
        y_pred.append(is_pred_abnormal)
        scores.append(pred_score)

        results.append({
            "video_id": row.get("video_id", video_filename),
            "file_name": video_filename,
            "case_id": case_id,
            "lighting": lighting,
            "object_type": obj_type,
            "ground_truth": ground_truth_label,
            "y_true": is_gt_abnormal,
            "y_pred": is_pred_abnormal,
            "pred_label": pred_label,
            "score": pred_score,
            "cand_x": cand["x"],
            "cand_y": cand["y"],
            "cand_w": cand["w"],
            "cand_h": cand["h"],
            "confirmed_tracks": decision["confirmed_tracks_count"],
            "rejected_bubbles": decision["rejected_bubbles_count"],
            "rejected_glares": decision["rejected_glares_count"],
        })

    # Tính toán toàn bộ Metrics đánh giá khoa học
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    # cm format: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = cm.ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    try:
        auc = roc_auc_score(y_true, scores)
    except Exception:
        auc = 0.0

    print("=======================================================")
    print(f"            KẾT QUẢ ĐÁNH GIÁ TẬP {split.upper()}")
    print("=======================================================")
    print(f"Tổng số mẫu đánh giá : {len(y_true)}")
    print(f"Accuracy             : {acc * 100:.2f}%")
    print(f"Precision            : {prec * 100:.2f}%")
    print(f"Recall (Độ nhạy)     : {rec * 100:.2f}%")
    print(f"F1-Score             : {f1 * 100:.2f}%")
    print(f"Specificity (Độ đặc hiệu - Chống báo động giả bọt khí/lóa): {specificity * 100:.2f}%")
    print(f"ROC-AUC Score        : {auc:.4f}")
    print("\nConfusion Matrix:")
    print(f"  [TN: {tn},  FP: {fp}]  (Hàng 0: Chai NORMAL thực tế)")
    print(f"  [FN: {fn},  TP: {tp}]  (Hàng 1: Chai ABNORMAL thực tế)")
    print("=======================================================\n")

    # Xuất file CSV kết quả chi tiết
    out_p = Path(output_csv)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    res_df = pd.DataFrame(results)
    res_df.to_csv(out_p, index=False, encoding="utf-8")
    print(f"Bảng kết quả chi tiết đã được lưu tại: {out_p}")

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "specificity": specificity,
        "roc_auc": auc,
        "confusion_matrix": cm.tolist(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="test", choices=["test", "val", "train"])
    parser.add_argument("--max_frames", type=int, default=150)
    parser.add_argument("--frame_step", type=int, default=2)
    parser.add_argument("--output_csv", type=str, default="experiments/results/metrics/kinematics/kinematic_test_metrics.csv")
    args = parser.parse_args()

    run_evaluation(
        split=args.split,
        max_frames=args.max_frames,
        frame_step=args.frame_step,
        output_csv=args.output_csv,
    )
