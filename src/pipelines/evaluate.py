"""
Pipeline đánh giá mô hình phân loại dị vật (Accuracy, Precision, Recall, F1, ROC-AUC).
"""

import os
import argparse
import pandas as pd
from src.utils.metrics import compute_classification_metrics, compute_auc_score
from src.utils.logger import setup_logger

def evaluate_model(metrics_csv_path="experiments/results/metrics/patchcore/baseline_metrics.csv"):
    logger = setup_logger(name="Evaluation")
    
    if not os.path.exists(metrics_csv_path):
        logger.warning(f"Không tìm thấy file kết quả tại: {metrics_csv_path}")
        return

    df = pd.read_csv(metrics_csv_path)
    logger.info(f"Đọc dữ liệu đánh giá từ {metrics_csv_path} (Tổng số mẫu: {len(df)})")
    
    if "y_true" in df.columns and "y_pred" in df.columns:
        metrics = compute_classification_metrics(df["y_true"], df["y_pred"])
        logger.info(f"Kết quả phân loại: {metrics}")
    
    if "y_true" in df.columns and "anomaly_score" in df.columns:
        auc = compute_auc_score(df["y_true"], df["anomaly_score"])
        logger.info(f"Chỉ số ROC-AUC: {auc:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics_csv", type=str, default="experiments/results/metrics/patchcore/baseline_metrics.csv")
    args = parser.parse_args()
    evaluate_model(args.metrics_csv)
