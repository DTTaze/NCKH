"""
Tính toán các chỉ số đánh giá học máy và thị giác máy tính cho bài toán NCKH.
Chỉ số: Accuracy, Precision, Recall, F1-Score, ROC-AUC, PR-AUC.
"""

try:
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

def compute_classification_metrics(y_true, y_pred):
    """
    Tính bộ chỉ số phân loại nhị phân (Accuracy, Precision, Recall, F1).
    """
    if SKLEARN_AVAILABLE:
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        cm = confusion_matrix(y_true, y_pred).tolist()
    else:
        # Fallback thuần Python
        total = len(y_true)
        correct = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp)
        acc = correct / total if total > 0 else 0.0

        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        cm = [[tn, fp], [fn, tp]]

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "confusion_matrix": cm
    }

def compute_auc_score(y_true, anomaly_scores):
    """
    Tính diện tích dưới đường cong ROC (ROC-AUC).
    """
    try:
        auc = roc_auc_score(y_true, anomaly_scores)
        return float(auc)
    except Exception:
        return 0.0
