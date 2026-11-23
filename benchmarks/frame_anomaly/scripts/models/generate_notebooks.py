"""
Generates clean, standardized Jupyter notebooks (.ipynb v4):
- `notebooks/04_frame_level_model_comparison.ipynb`
- `notebooks/05_patchcore_frame_benchmark.ipynb`
- `notebooks/06_efficientad_frame_benchmark.ipynb`
- `notebooks/07_reverse_distillation_frame_benchmark.ipynb`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from src.benchmark.data import find_project_dir


def _md_cell(cell_id: str, text: str) -> Dict[str, Any]:
    lines = text.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }


def _code_cell(cell_id: str, code: str) -> Dict[str, Any]:
    lines = code.strip("\n").splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def _notebook_doc(cells: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_notebook_05_patchcore() -> Dict[str, Any]:
    cells = [
        _md_cell(
            "pc_intro",
            """# 05 — Benchmark phát hiện dị vật theo frame với PatchCore (`pilot`)

**Phương pháp tham chiếu:** [Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html).

- **Đặc trưng & Memory Bank:** Trích xuất đặc trưng patch cục bộ đa tầng (`layer2`, `layer3` của `ResNet18_Weights.DEFAULT` với `AvgPool2d(3×3)`) trên ROI chất lỏng chuẩn hóa `512×256` (`fill_rule="zero"`). Chỉ đưa vào bể đặc trưng các patch hợp lệ nằm trong vùng chất lỏng (`valid_mask`) và đạt ngưỡng hỗ trợ (`support_mask`) trên tập `train_normal` (439 ROI từ 12 video normal).
- **Coreset Subsampling:** Giảm kích thước memory bank bằng thuật toán *greedy k-Center coreset* (với chiếu ngẫu nhiên cố định `random_seed=1024`), lưu trữ coreset đại diện và tính điểm dị thường bằng khoảng cách láng giềng gần nhất có trọng số mật độ (*density re-weighting*).
- **Giao thức chống rò rỉ (`pilot`):** Huấn luyện chỉ dùng `train_normal`; hiệu chỉnh ngưỡng chỉ dùng `val_calibration` normal (`quantile=0.99`, `primary_pooling="max"`, 425 frame từ 4 video); đánh giá trên 3.107 frame test đã khóa (`test_normal` và `test_anomaly`). Kết quả trên bộ test hiện tại được gắn nhãn **`pilot`**.
""",
        ),
        _code_cell(
            "pc_setup",
            """from pathlib import Path
import json
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

cwd = Path.cwd().resolve()
PROJECT_DIR = next(
    (
        p for p in (cwd, *cwd.parents, cwd / "benchmarks" / "frame_anomaly", cwd / "NCKH" / "benchmarks" / "frame_anomaly", cwd / "kien", cwd / "NCKH" / "kien")
        if (p / "phase3_frame_benchmark.py").is_file()
        and (p / "configs" / "frame_anomaly_models.yaml").is_file()
    ),
    None,
)
if PROJECT_DIR is None:
    raise FileNotFoundError("Không tìm thấy thư mục gốc NCKH/kien")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.benchmark.data import (
    find_project_dir,
    get_model_artifact_dir,
    get_phase2_run_dir,
    load_benchmark_config,
    load_phase2_config,
    load_phase2_dataset_bundle,
    load_train_normal_samples,
)
from src.benchmark.metrics import compute_model_metrics_tables
from src.benchmark.protocol import verify_model_artifact_directory
from src.models.patchcore.adapter import MaskAwarePatchCore
from src.models.patchcore.fit import calibrate_patchcore, fit_patchcore, score_patchcore

PROJECT_DIR = find_project_dir()
CFG_BENCH = load_benchmark_config(PROJECT_DIR)
CFG2 = load_phase2_config(PROJECT_DIR, CFG_BENCH)

STUDY_ID = os.environ.get("BENCHMARK_STUDY_ID", CFG_BENCH["study_id"])
STUDY_STATUS = CFG_BENCH.get("study_status", "pilot")
PHASE2_RUN_ID = CFG_BENCH["phase2_run_id"]
MODEL_CFG = CFG_BENCH["models"]["patchcore"]
MODEL_RUN_ID = os.environ.get("PATCHCORE_RUN_ID", MODEL_CFG["model_run_id"])
DEVICE = os.environ.get("PATCHCORE_DEVICE", MODEL_CFG.get("device", "cuda"))

# Chế độ mặc định: chỉ đọc artifact nếu đã chạy xong; đặt FORCE_RERUN=True để fit/calibrate/score lại
FORCE_RERUN = False

RUN_DIR = get_phase2_run_dir(PROJECT_DIR, CFG_BENCH, PHASE2_RUN_ID)
ARTIFACT_DIR = get_model_artifact_dir(PROJECT_DIR, CFG_BENCH, "patchcore", study_id=STUDY_ID, model_run_id=MODEL_RUN_ID)

print(f"Study ID:      {STUDY_ID} ({STUDY_STATUS})")
print(f"Phase 2 Run:   {PHASE2_RUN_ID} -> {RUN_DIR}")
print(f"Model Run ID:  {MODEL_RUN_ID} (device={DEVICE})")
print(f"Artifact Dir:  {ARTIFACT_DIR}")
""",
        ),
        _md_cell(
            "pc_sec1_md",
            """## 1. Kiểm tra manifest, provenance và cấu hình PatchCore

Kiểm tra tính toàn vẹn của manifest, split theo nhóm video, danh sách 439 ROI `train_normal` và cấu hình PatchCore trước khi chạy hoặc đọc artifact.
""",
        ),
        _code_cell(
            "pc_sec1_code",
            """bundle = load_phase2_dataset_bundle(RUN_DIR, cfg2=CFG2)
prov_df = pd.DataFrame([
    {"field": k, "value": v}
    for k, v in bundle["provenance_hashes"].items()
])
display(prov_df)
display(pd.DataFrame([MODEL_CFG]))
""",
        ),
        _md_cell(
            "pc_sec2_md",
            """## 2. Dự toán VRAM/RAM, thử batch nhỏ và Fit / Load Checkpoint

Thực hiện smoke test trích xuất đặc trưng trên batch nhỏ, dự toán bộ nhớ cho 439 ROI `512×256`, và kiểm tra lưới hỗ trợ (`support_mask`) căn đúng thân chai. Nếu checkpoint đã tồn tại và `FORCE_RERUN=False`, notebook tải trực tiếp checkpoint đã khóa.
""",
        ),
        _code_cell(
            "pc_sec2_code",
            """ckpt_path = ARTIFACT_DIR / "checkpoint" / "patchcore_memory_bank.pt"
if FORCE_RERUN or not ckpt_path.is_file():
    fit_res = fit_patchcore(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )
    detector = fit_res["detector"]
else:
    detector = MaskAwarePatchCore(device=DEVICE, img_size=tuple(MODEL_CFG["img_size"]))
    detector.load(ckpt_path, expected_hashes=bundle["provenance_hashes"], expected_img_size=tuple(MODEL_CFG["img_size"]))

ckpt_meta = json.loads((ARTIFACT_DIR / "checkpoint" / "checkpoint_meta.json").read_text(encoding="utf-8"))
summary_cols = [
    "model_name", "backbone", "layers", "img_size", "patch_grid", "feature_dim",
    "train_samples_count", "supported_patches", "total_patches", "support_ratio",
    "candidate_valid_patches", "coreset_sampling_ratio", "memory_bank_size",
    "raw_patch_features_mb", "estimated_coreset_mb",
]
display(pd.DataFrame([{k: ckpt_meta.get(k) for k in summary_cols}]))
""",
        ),
        _md_cell(
            "pc_sec3_md",
            """## 3. Hiệu chỉnh ngưỡng trên `val_calibration` normal

Ngưỡng quyết định được tính trên 425 frame thuộc 4 video `val_calibration` normal bằng `primary_pooling="max"` và `frame_quantile=0.99`. Không dùng tập test để chọn hay chuẩn hóa ngưỡng.
""",
        ),
        _code_cell(
            "pc_sec3_code",
            """cal_path = ARTIFACT_DIR / "calibration.json"
if FORCE_RERUN or not cal_path.is_file():
    calibration = calibrate_patchcore(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )
else:
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))

cal_summary = {
    k: calibration.get(k)
    for k in (
        "model_name", "source_split", "primary_pooling", "target_frame_quantile",
        "frame_threshold", "inspectable_frames", "calibration_videos_count",
        "empirical_exceed_count", "empirical_exceed_rate",
        "frame_score_min", "frame_score_median", "frame_score_max",
    )
}
display(pd.DataFrame([cal_summary]))
display(pd.DataFrame(calibration.get("observation_windows", [])))
print("Lưu ý:", calibration.get("warning"))
""",
        ),
        _md_cell(
            "pc_sec4_md",
            """## 4. Chấm điểm toàn bộ 3.107 frame test và kiểm tra hợp đồng đầu ra

Mọi frame thuộc 25 video test (`test_normal`, `test_anomaly`) được tái tạo ROI chất lỏng từ video gốc và JSON annotation, chấm điểm liên tục và kiểm tra hợp đồng đầu ra (`verify_model_artifact_directory`).
""",
        ),
        _code_cell(
            "pc_sec4_code",
            """scores_path = ARTIFACT_DIR / "test_frame_scores.csv"
if FORCE_RERUN or not scores_path.is_file():
    score_patchcore(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )

verified = verify_model_artifact_directory(
    artifact_dir=ARTIFACT_DIR,
    expected_model="PatchCore",
    expected_provenance_hashes=bundle["provenance_hashes"],
    require_zero_failed_frames=True,
)
scores_df = verified["scores_df"]
coverage_df = verified["coverage_df"]
failed_df = verified["failed_df"]

print(f"Verified PatchCore test frames: {len(scores_df)} | Failed frames: {len(failed_df)}")
display(coverage_df[coverage_df["included"] == True][["video", "split", "selected", "scored", "errors"]])
""",
        ),
        _md_cell(
            "pc_sec5_md",
            """## 5. Bảng metric tạm theo frame, loại dị vật và video (`pilot`)

Tính toán bằng module dùng chung `src/benchmark/metrics.py`. Bảng so sánh ghép cặp chính thức giữa 4 mô hình nằm ở `notebooks/04_frame_level_model_comparison.ipynb`.
""",
        ),
        _code_cell(
            "pc_sec5_code",
            """tables = compute_model_metrics_tables(scores_df, models=["PatchCore"], study_status=STUDY_STATUS)
main_cols = [
    "study_status", "model", "n_videos", "n_frames", "n_positive", "n_negative",
    "tp", "fp", "fn", "tn", "recall_at_locked_threshold", "specificity",
    "fp_per_1000_normal", "precision", "f1", "balanced_accuracy", "auroc", "auprc", "mean_latency_ms",
]
display(tables["frame_metrics"][main_cols].round(4))
display(tables["by_category"][[
    "model", "category", "n_videos", "n_frames", "n_positive", "n_negative",
    "tp", "fp", "fn", "tn", "recall", "specificity", "f1", "auprc", "undefined_reason",
]].round(4))
""",
        ),
        _md_cell(
            "pc_sec6_md",
            """## 6. Gallery TP/FP/FN/TN, bản đồ nhiệt trên ROI và đường dẫn artifact

Bản đồ nhiệt (`SHOW_HEATMAP=True`) chỉ dùng để minh họa định tính vùng kích hoạt trên ROI chất lỏng `512×256`, không dùng làm metric định vị pixel khi chưa có mask ground-truth cho dị vật.
""",
        ),
        _code_cell(
            "pc_sec6_code",
            """from frame_visualization import show_examples

VIS_CASE = "TP"         # TP, FN, FP, TN
VIS_COUNT = 4
SHOW_HEATMAP = True

fig, examples = show_examples(
    scores_df,
    PROJECT_DIR,
    model="PatchCore",
    case=VIS_CASE,
    count=VIS_COUNT,
    show_heatmap=SHOW_HEATMAP,
    padim_device=DEVICE,
    study_id=STUDY_ID,
    save_path=ARTIFACT_DIR / "inspection" / f"PatchCore_{VIS_CASE}.png",
)
display(examples[["video", "frame_idx", "category", "label", "pred", "score", "threshold"]])
plt.show()

artifact_listing = pd.DataFrame([
    {"artifact": "checkpoint/", "path": str(ARTIFACT_DIR / "checkpoint")},
    {"artifact": "calibration.json", "path": str(ARTIFACT_DIR / "calibration.json")},
    {"artifact": "test_frame_scores.csv", "path": str(ARTIFACT_DIR / "test_frame_scores.csv")},
    {"artifact": "coverage_by_video.csv", "path": str(ARTIFACT_DIR / "coverage_by_video.csv")},
    {"artifact": "failed_frames.csv", "path": str(ARTIFACT_DIR / "failed_frames.csv")},
    {"artifact": "protocol.json", "path": str(ARTIFACT_DIR / "protocol.json")},
])
display(artifact_listing)
""",
        ),
    ]
    return _notebook_doc(cells)


def build_notebook_06_efficientad() -> Dict[str, Any]:
    cells = [
        _md_cell(
            "ead_intro",
            """# 06 — Benchmark phát hiện dị vật theo frame với EfficientAD (`pilot`)

**Phương pháp tham chiếu:** [Batzner et al., *EfficientAD: Accurate Visual Anomaly Detection at Millisecond-Level Latencies*, WACV 2024](https://openaccess.thecvf.com/content/WACV2024/html/Batzner_EfficientAD_Accurate_Visual_Anomaly_Detection_at_Millisecond-Level_Latencies_WACV_2024_paper.html).

- **Kiến trúc 3 nhánh:**
  1. **Teacher $T$:** Trích đặc trưng đa tầng từ `ResNet18_Weights.DEFAULT` đã đóng băng, chiếu sang không gian `out_channels=192` ở độ phân giải `64×32` và chuẩn hóa theo kỳ vọng/độ lệch chuẩn kênh $(\\mu_T, \\sigma_T)$ tính trên tập con fit thuộc `train_normal`.
  2. **Student $S$ (PDN):** Mạng tích chập cục bộ nhanh với 2 đầu ra $(S_{st}, S_{ae})$, huấn luyện bằng *online hard patch mining* (`quantile=0.99`) trên các patch hợp lệ kèm nhiễu tổng hợp chống tổng quát hóa quá mức.
  3. **Global Autoencoder $A$:** Mã hóa toàn bộ ROI chất lỏng `512×256` qua nút cổ chai (`latent_dim=128`) để nắm bắt cấu trúc toàn cục của cột chất lỏng.
- **Tách biệt thống kê chuẩn hóa bản đồ nội bộ với ngưỡng quyết định:** Các phân vị chuẩn hóa bản đồ $q_{0.90}, q_{0.995}$ của hai nhánh $(M_{st}, M_{ae})$ được ước lượng trên 3 video `train_normal` tách rời theo nhóm video (không chạm tới `val_calibration` hay `test_*`). Ngưỡng quyết định frame vẫn được khóa độc lập trên `val_calibration` (`frame_quantile=0.99`, `primary_pooling="max"`).
""",
        ),
        _code_cell(
            "ead_setup",
            """from pathlib import Path
import json
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

cwd = Path.cwd().resolve()
PROJECT_DIR = next(
    (
        p for p in (cwd, *cwd.parents, cwd / "benchmarks" / "frame_anomaly", cwd / "NCKH" / "benchmarks" / "frame_anomaly", cwd / "kien", cwd / "NCKH" / "kien")
        if (p / "phase3_frame_benchmark.py").is_file()
        and (p / "configs" / "frame_anomaly_models.yaml").is_file()
    ),
    None,
)
if PROJECT_DIR is None:
    raise FileNotFoundError("Không tìm thấy thư mục gốc NCKH/kien")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.benchmark.data import (
    find_project_dir,
    get_model_artifact_dir,
    get_phase2_run_dir,
    load_benchmark_config,
    load_phase2_config,
    load_phase2_dataset_bundle,
)
from src.benchmark.metrics import compute_model_metrics_tables
from src.benchmark.protocol import verify_model_artifact_directory
from src.models.efficientad.adapter import MaskAwareEfficientAD
from src.models.efficientad.fit import calibrate_efficientad, fit_efficientad, score_efficientad

PROJECT_DIR = find_project_dir()
CFG_BENCH = load_benchmark_config(PROJECT_DIR)
CFG2 = load_phase2_config(PROJECT_DIR, CFG_BENCH)

STUDY_ID = os.environ.get("BENCHMARK_STUDY_ID", CFG_BENCH["study_id"])
STUDY_STATUS = CFG_BENCH.get("study_status", "pilot")
PHASE2_RUN_ID = CFG_BENCH["phase2_run_id"]
MODEL_CFG = CFG_BENCH["models"]["efficientad"]
MODEL_RUN_ID = os.environ.get("EFFICIENTAD_RUN_ID", MODEL_CFG["model_run_id"])
DEVICE = os.environ.get("EFFICIENTAD_DEVICE", MODEL_CFG.get("device", "cuda"))

FORCE_RERUN = False

RUN_DIR = get_phase2_run_dir(PROJECT_DIR, CFG_BENCH, PHASE2_RUN_ID)
ARTIFACT_DIR = get_model_artifact_dir(PROJECT_DIR, CFG_BENCH, "efficientad", study_id=STUDY_ID, model_run_id=MODEL_RUN_ID)

print(f"Study ID:      {STUDY_ID} ({STUDY_STATUS})")
print(f"Phase 2 Run:   {PHASE2_RUN_ID} -> {RUN_DIR}")
print(f"Model Run ID:  {MODEL_RUN_ID} (device={DEVICE})")
print(f"Artifact Dir:  {ARTIFACT_DIR}")
""",
        ),
        _md_cell(
            "ead_sec1_md",
            """## 1. Kiểm tra manifest, provenance và cấu hình EfficientAD
""",
        ),
        _code_cell(
            "ead_sec1_code",
            """bundle = load_phase2_dataset_bundle(RUN_DIR, cfg2=CFG2)
display(pd.DataFrame([{"field": k, "value": v} for k, v in bundle["provenance_hashes"].items()]))
display(pd.DataFrame([MODEL_CFG]))
""",
        ),
        _md_cell(
            "ead_sec2_md",
            """## 2. Huấn luyện / Tải Checkpoint và kiểm tra thống kê chuẩn hóa bản đồ nội bộ

Hiển thị rõ danh sách video `train_normal` dùng để cập nhật gradient (`fit_video_ids`) và danh sách video `train_normal` dùng để tính quantile chuẩn hóa bản đồ nội bộ (`internal_norm_video_ids`), cùng lịch sử hội tụ của hàm mất mát.
""",
        ),
        _code_cell(
            "ead_sec2_code",
            """ckpt_path = ARTIFACT_DIR / "checkpoint" / "efficientad_weights.pt"
if FORCE_RERUN or not ckpt_path.is_file():
    fit_res = fit_efficientad(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )
    detector = fit_res["detector"]
else:
    detector = MaskAwareEfficientAD(device=DEVICE, img_size=tuple(MODEL_CFG["img_size"]))
    detector.load(ckpt_path, expected_hashes=bundle["provenance_hashes"], expected_img_size=tuple(MODEL_CFG["img_size"]))

ckpt_meta = json.loads((ARTIFACT_DIR / "checkpoint" / "checkpoint_meta.json").read_text(encoding="utf-8"))
display(pd.DataFrame([{
    "model_name": ckpt_meta.get("model_name"),
    "teacher_backbone": ckpt_meta.get("teacher_backbone"),
    "out_channels": ckpt_meta.get("out_channels"),
    "ae_latent_dim": ckpt_meta.get("ae_latent_dim"),
    "train_steps": ckpt_meta.get("train_steps"),
    "fit_subset_samples_count": ckpt_meta.get("fit_subset_samples_count"),
    "internal_norm_subset_samples_count": ckpt_meta.get("internal_norm_subset_samples_count"),
    "auxiliary_data_source": ckpt_meta.get("auxiliary_data_source"),
}]))
print("Thống kê chuẩn hóa bản đồ nội bộ (từ train_normal holdout, KHÔNG dùng val_calibration hay test):")
display(pd.DataFrame([ckpt_meta.get("map_norm_stats", {})]))
display(pd.DataFrame(ckpt_meta.get("training_history", [])))
""",
        ),
        _md_cell(
            "ead_sec3_md",
            """## 3. Hiệu chỉnh ngưỡng quyết định trên `val_calibration` normal
""",
        ),
        _code_cell(
            "ead_sec3_code",
            """cal_path = ARTIFACT_DIR / "calibration.json"
if FORCE_RERUN or not cal_path.is_file():
    calibration = calibrate_efficientad(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )
else:
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))

display(pd.DataFrame([{
    k: calibration.get(k)
    for k in (
        "model_name", "source_split", "primary_pooling", "target_frame_quantile",
        "frame_threshold", "inspectable_frames", "calibration_videos_count",
        "empirical_exceed_count", "empirical_exceed_rate",
        "frame_score_min", "frame_score_median", "frame_score_max",
    )
}]))
""",
        ),
        _md_cell(
            "ead_sec4_md",
            """## 4. Chấm điểm toàn bộ 3.107 frame test và đo thời gian suy luận (CUDA sync sau warmup)
""",
        ),
        _code_cell(
            "ead_sec4_code",
            """scores_path = ARTIFACT_DIR / "test_frame_scores.csv"
if FORCE_RERUN or not scores_path.is_file():
    score_efficientad(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )

verified = verify_model_artifact_directory(
    artifact_dir=ARTIFACT_DIR,
    expected_model="EfficientAD",
    expected_provenance_hashes=bundle["provenance_hashes"],
    require_zero_failed_frames=True,
)
scores_df = verified["scores_df"]
coverage_df = verified["coverage_df"]
failed_df = verified["failed_df"]

print(
    f"Verified EfficientAD test frames: {len(scores_df)} | Failed: {len(failed_df)} | "
    f"Mean latency: {scores_df['latency_ms'].mean():.3f} ms (median: {scores_df['latency_ms'].median():.3f} ms)"
)
display(coverage_df[coverage_df["included"] == True][["video", "split", "selected", "scored", "errors"]])
""",
        ),
        _md_cell(
            "ead_sec5_md",
            """## 5. Bảng metric tạm theo frame và theo loại dị vật (`pilot`)
""",
        ),
        _code_cell(
            "ead_sec5_code",
            """tables = compute_model_metrics_tables(scores_df, models=["EfficientAD"], study_status=STUDY_STATUS)
main_cols = [
    "study_status", "model", "n_videos", "n_frames", "n_positive", "n_negative",
    "tp", "fp", "fn", "tn", "recall_at_locked_threshold", "specificity",
    "fp_per_1000_normal", "precision", "f1", "balanced_accuracy", "auroc", "auprc", "mean_latency_ms",
]
display(tables["frame_metrics"][main_cols].round(4))
display(tables["by_category"][[
    "model", "category", "n_videos", "n_frames", "n_positive", "n_negative",
    "tp", "fp", "fn", "tn", "recall", "specificity", "f1", "auprc", "undefined_reason",
]].round(4))
""",
        ),
        _md_cell(
            "ead_sec6_md",
            """## 6. Gallery TP/FP/FN/TN, bản đồ nhiệt và đường dẫn artifact
""",
        ),
        _code_cell(
            "ead_sec6_code",
            """from frame_visualization import show_examples

VIS_CASE = "TP"
VIS_COUNT = 4
SHOW_HEATMAP = True

fig, examples = show_examples(
    scores_df,
    PROJECT_DIR,
    model="EfficientAD",
    case=VIS_CASE,
    count=VIS_COUNT,
    show_heatmap=SHOW_HEATMAP,
    padim_device=DEVICE,
    study_id=STUDY_ID,
    save_path=ARTIFACT_DIR / "inspection" / f"EfficientAD_{VIS_CASE}.png",
)
display(examples[["video", "frame_idx", "category", "label", "pred", "score", "threshold"]])
plt.show()

display(pd.DataFrame([
    {"artifact": name, "path": str(ARTIFACT_DIR / name)}
    for name in ("checkpoint", "calibration.json", "test_frame_scores.csv", "coverage_by_video.csv", "failed_frames.csv", "protocol.json")
]))
""",
        ),
    ]
    return _notebook_doc(cells)


def build_notebook_07_reverse_distillation() -> Dict[str, Any]:
    cells = [
        _md_cell(
            "rd_intro",
            """# 07 — Benchmark phát hiện dị vật theo frame với Reverse Distillation (`pilot`)

**Phương pháp tham chiếu:** [Deng & Li, *Anomaly Detection via Reverse Distillation From One-Class Embedding*, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Deng_Anomaly_Detection_via_Reverse_Distillation_From_One-Class_Embedding_CVPR_2022_paper.html).

- **Encoder – One-Class Bottleneck – Reverse Decoder:**
  - Encoder `ResNet18_Weights.DEFAULT` đã đóng băng trích xuất tháp đặc trưng 3 tỉ lệ (`layer1`: `64×128×64`, `layer2`: `128×64×32`, `layer3`: `256×32×16`).
  - Khối *Multi-scale Feature Fusion (MFF)* và *One-Class Embedding (OCE)* nén đặc trưng đa tỉ lệ vào nút cổ chai `256×16×8` (không dùng skip-connection), buộc Decoder khôi phục lại đặc trưng bình thường từ biểu diễn nén một lớp.
  - Bản đồ điểm dị thường là trung bình khoảng cách cosine $1 - \\cos(f_k, \\hat{f}_k)$ trên cả 3 tỉ lệ sau khi nội suy song tuyến về kích thước chuẩn `512×256` và áp mặt nạ `inspectable_mask`.
- **Chọn checkpoint tốt nhất không nhìn test (và không nhìn `val_calibration`):** Tập `train_normal` (12 video) được tách theo nhóm video thành 10 video huấn luyện decoder và 2 video giám sát nội bộ (`internal_monitor_video_ids`) để chọn `best_epoch` có sai số cosine thấp nhất và kiểm tra hiện tượng overfit cũng như tỷ lệ hotspot ở biên chai.
""",
        ),
        _code_cell(
            "rd_setup",
            """from pathlib import Path
import json
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

cwd = Path.cwd().resolve()
PROJECT_DIR = next(
    (
        p for p in (cwd, *cwd.parents, cwd / "benchmarks" / "frame_anomaly", cwd / "NCKH" / "benchmarks" / "frame_anomaly", cwd / "kien", cwd / "NCKH" / "kien")
        if (p / "phase3_frame_benchmark.py").is_file()
        and (p / "configs" / "frame_anomaly_models.yaml").is_file()
    ),
    None,
)
if PROJECT_DIR is None:
    raise FileNotFoundError("Không tìm thấy thư mục gốc NCKH/kien")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.benchmark.data import (
    find_project_dir,
    get_model_artifact_dir,
    get_phase2_run_dir,
    load_benchmark_config,
    load_phase2_config,
    load_phase2_dataset_bundle,
)
from src.benchmark.metrics import compute_model_metrics_tables
from src.benchmark.protocol import verify_model_artifact_directory
from src.models.reverse_distillation.adapter import MaskAwareReverseDistillation
from src.models.reverse_distillation.fit import (
    calibrate_reverse_distillation,
    fit_reverse_distillation,
    score_reverse_distillation,
)

PROJECT_DIR = find_project_dir()
CFG_BENCH = load_benchmark_config(PROJECT_DIR)
CFG2 = load_phase2_config(PROJECT_DIR, CFG_BENCH)

STUDY_ID = os.environ.get("BENCHMARK_STUDY_ID", CFG_BENCH["study_id"])
STUDY_STATUS = CFG_BENCH.get("study_status", "pilot")
PHASE2_RUN_ID = CFG_BENCH["phase2_run_id"]
MODEL_CFG = CFG_BENCH["models"]["reverse_distillation"]
MODEL_RUN_ID = os.environ.get("RD_RUN_ID", MODEL_CFG["model_run_id"])
DEVICE = os.environ.get("RD_DEVICE", MODEL_CFG.get("device", "cuda"))

FORCE_RERUN = False

RUN_DIR = get_phase2_run_dir(PROJECT_DIR, CFG_BENCH, PHASE2_RUN_ID)
ARTIFACT_DIR = get_model_artifact_dir(
    PROJECT_DIR, CFG_BENCH, "reverse_distillation", study_id=STUDY_ID, model_run_id=MODEL_RUN_ID
)

print(f"Study ID:      {STUDY_ID} ({STUDY_STATUS})")
print(f"Phase 2 Run:   {PHASE2_RUN_ID} -> {RUN_DIR}")
print(f"Model Run ID:  {MODEL_RUN_ID} (device={DEVICE})")
print(f"Artifact Dir:  {ARTIFACT_DIR}")
""",
        ),
        _md_cell(
            "rd_sec1_md",
            """## 1. Kiểm tra manifest, provenance và cấu hình Reverse Distillation
""",
        ),
        _code_cell(
            "rd_sec1_code",
            """bundle = load_phase2_dataset_bundle(RUN_DIR, cfg2=CFG2)
display(pd.DataFrame([{"field": k, "value": v} for k, v in bundle["provenance_hashes"].items()]))
display(pd.DataFrame([MODEL_CFG]))
""",
        ),
        _md_cell(
            "rd_sec2_md",
            """## 2. Huấn luyện / Tải Checkpoint, kiểm tra overfit và chẩn đoán hotspot vùng biên chai
""",
        ),
        _code_cell(
            "rd_sec2_code",
            """ckpt_path = ARTIFACT_DIR / "checkpoint" / "reverse_distillation_weights.pt"
if FORCE_RERUN or not ckpt_path.is_file():
    fit_res = fit_reverse_distillation(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )
    detector = fit_res["detector"]
else:
    detector = MaskAwareReverseDistillation(device=DEVICE, img_size=tuple(MODEL_CFG["img_size"]))
    detector.load(ckpt_path, expected_hashes=bundle["provenance_hashes"], expected_img_size=tuple(MODEL_CFG["img_size"]))

ckpt_meta = json.loads((ARTIFACT_DIR / "checkpoint" / "checkpoint_meta.json").read_text(encoding="utf-8"))
display(pd.DataFrame([{
    "model_name": ckpt_meta.get("model_name"),
    "backbone": ckpt_meta.get("backbone"),
    "layers": ckpt_meta.get("layers"),
    "multi_scale_grids": ckpt_meta.get("multi_scale_grids"),
    "epochs": ckpt_meta.get("epochs"),
    "best_epoch": ckpt_meta.get("best_epoch"),
    "best_internal_monitor_loss": ckpt_meta.get("best_internal_monitor_loss"),
    "checkpoint_selection_policy": ckpt_meta.get("checkpoint_selection_policy"),
}]))
print("Chẩn đoán hotspot vùng biên chai (outer 3px ring vs interior trên tập monitor normal):")
display(pd.DataFrame([ckpt_meta.get("border_hotspot_diagnostic", {})]))
hist_df = pd.DataFrame(ckpt_meta.get("training_history", []))
display(hist_df.tail(10))
""",
        ),
        _md_cell(
            "rd_sec3_md",
            """## 3. Hiệu chỉnh ngưỡng quyết định trên `val_calibration` normal
""",
        ),
        _code_cell(
            "rd_sec3_code",
            """cal_path = ARTIFACT_DIR / "calibration.json"
if FORCE_RERUN or not cal_path.is_file():
    calibration = calibrate_reverse_distillation(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )
else:
    calibration = json.loads(cal_path.read_text(encoding="utf-8"))

display(pd.DataFrame([{
    k: calibration.get(k)
    for k in (
        "model_name", "source_split", "primary_pooling", "target_frame_quantile",
        "frame_threshold", "inspectable_frames", "calibration_videos_count",
        "empirical_exceed_count", "empirical_exceed_rate",
        "frame_score_min", "frame_score_median", "frame_score_max",
    )
}]))
""",
        ),
        _md_cell(
            "rd_sec4_md",
            """## 4. Chấm điểm toàn bộ 3.107 frame test và kiểm tra hợp đồng đầu ra
""",
        ),
        _code_cell(
            "rd_sec4_code",
            """scores_path = ARTIFACT_DIR / "test_frame_scores.csv"
if FORCE_RERUN or not scores_path.is_file():
    score_reverse_distillation(
        project_dir=PROJECT_DIR,
        study_id=STUDY_ID,
        model_run_id=MODEL_RUN_ID,
        device_override=DEVICE,
    )

verified = verify_model_artifact_directory(
    artifact_dir=ARTIFACT_DIR,
    expected_model="Reverse_Distillation",
    expected_provenance_hashes=bundle["provenance_hashes"],
    require_zero_failed_frames=True,
)
scores_df = verified["scores_df"]
coverage_df = verified["coverage_df"]
failed_df = verified["failed_df"]

print(
    f"Verified Reverse_Distillation test frames: {len(scores_df)} | Failed: {len(failed_df)} | "
    f"Mean latency: {scores_df['latency_ms'].mean():.3f} ms"
)
display(coverage_df[coverage_df["included"] == True][["video", "split", "selected", "scored", "errors"]])
""",
        ),
        _md_cell(
            "rd_sec5_md",
            """## 5. Bảng metric tạm theo frame và theo loại dị vật (`pilot`)
""",
        ),
        _code_cell(
            "rd_sec5_code",
            """tables = compute_model_metrics_tables(scores_df, models=["Reverse_Distillation"], study_status=STUDY_STATUS)
main_cols = [
    "study_status", "model", "n_videos", "n_frames", "n_positive", "n_negative",
    "tp", "fp", "fn", "tn", "recall_at_locked_threshold", "specificity",
    "fp_per_1000_normal", "precision", "f1", "balanced_accuracy", "auroc", "auprc", "mean_latency_ms",
]
display(tables["frame_metrics"][main_cols].round(4))
display(tables["by_category"][[
    "model", "category", "n_videos", "n_frames", "n_positive", "n_negative",
    "tp", "fp", "fn", "tn", "recall", "specificity", "f1", "auprc", "undefined_reason",
]].round(4))
""",
        ),
        _md_cell(
            "rd_sec6_md",
            """## 6. Gallery TP/FP/FN/TN, bản đồ nhiệt và đường dẫn artifact
""",
        ),
        _code_cell(
            "rd_sec6_code",
            """from frame_visualization import show_examples

VIS_CASE = "TP"
VIS_COUNT = 4
SHOW_HEATMAP = True

fig, examples = show_examples(
    scores_df,
    PROJECT_DIR,
    model="Reverse_Distillation",
    case=VIS_CASE,
    count=VIS_COUNT,
    show_heatmap=SHOW_HEATMAP,
    padim_device=DEVICE,
    study_id=STUDY_ID,
    save_path=ARTIFACT_DIR / "inspection" / f"Reverse_Distillation_{VIS_CASE}.png",
)
display(examples[["video", "frame_idx", "category", "label", "pred", "score", "threshold"]])
plt.show()

display(pd.DataFrame([
    {"artifact": name, "path": str(ARTIFACT_DIR / name)}
    for name in ("checkpoint", "calibration.json", "test_frame_scores.csv", "coverage_by_video.csv", "failed_frames.csv", "protocol.json")
]))
""",
        ),
    ]
    return _notebook_doc(cells)


def build_notebook_04_comparison() -> Dict[str, Any]:
    cells = [
        _md_cell(
            "nb04_intro",
            """# 04 — So sánh ghép cặp bốn mô hình phát hiện dị vật theo frame và các baseline CV (`pilot`)

**Câu hỏi nghiên cứu:** Trên cùng bộ frame test đã gán nhãn, cùng vùng chất lỏng chuẩn hóa `512×256` (`fill_rule="zero"`), cùng mặt nạ kiểm tra và cùng quy tắc hiệu chỉnh ngưỡng trên `val_calibration` normal (`quantile=0.99`, `primary_pooling="max"`), bốn mô hình phát hiện dị vật một lớp (**PaDiM**, **PatchCore**, **EfficientAD**, **Reverse Distillation**) đạt hiệu năng phát hiện frame dị vật và độ bất định theo cụm video như thế nào?

### Bảng phân nhóm phương pháp

| Nhóm | Mô hình | Cơ chế biểu diễn & Điểm dị thường frame | Nguồn artifact |
| --- | --- | --- | --- |
| **Bốn mô hình anomaly chính** | **PaDiM** | Phân phối Gaussian đa biến theo vị trí patch (`ResNet18` layers 1–3, khoảng cách Mahalanobis) | Phase 2/3 tham chiếu (`export_existing.py`) |
| **Bốn mô hình anomaly chính** | **PatchCore** | Memory bank đặc trưng patch cục bộ + *greedy k-Center coreset* (`ResNet18` layers 2–3, khoảng cách láng giềng gần nhất có trọng số mật độ) | `notebooks/05_patchcore_frame_benchmark.ipynb` |
| **Bốn mô hình anomaly chính** | **EfficientAD** | Chưng cất cục bộ Teacher–Student (PDN) kết hợp Global Autoencoder (chuẩn hóa quantile nội bộ từ `train_normal`) | `notebooks/06_efficientad_frame_benchmark.ipynb` |
| **Bốn mô hình anomaly chính** | **Reverse_Distillation** | Mã hóa đa tỉ lệ + nút cổ chai một lớp (*One-Class Embedding*) + Decoder khôi phục ngược (sai khác cosine đa tỉ lệ) | `notebooks/07_reverse_distillation_frame_benchmark.ipynb` |
| **Ba baseline CV phụ** | **CV_Reference**, **CV_Gradient**, **CV_DoG** | Sai khác cường độ, gradient và Difference-of-Gaussians so với template median/MAD | `output/phase3_frame_benchmark/<run_id>/` |

> **Trạng thái nghiên cứu (`pilot`):** Bộ test của `phase2_run_02` (3.107 frame từ 25 video) đã từng được xem để phân tích lỗi ở Phase 3. Do đó toàn bộ kết quả so sánh trên tập này được đánh dấu rõ là **`pilot`**. Khi công bố kết quả cuối cùng, cần thu thập và khóa một tập video/session holdout mới dưới một `study_id` riêng trước khi chấm điểm.
""",
        ),
        _code_cell(
            "nb04_setup",
            """from pathlib import Path
import json
import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

cwd = Path.cwd().resolve()
PROJECT_DIR = next(
    (
        p for p in (cwd, *cwd.parents, cwd / "benchmarks" / "frame_anomaly", cwd / "NCKH" / "benchmarks" / "frame_anomaly", cwd / "kien", cwd / "NCKH" / "kien")
        if (p / "phase3_frame_benchmark.py").is_file()
        and (p / "configs" / "frame_anomaly_models.yaml").is_file()
    ),
    None,
)
if PROJECT_DIR is None:
    raise FileNotFoundError("Không tìm thấy thư mục gốc NCKH/kien")
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from src.benchmark import CV_BASELINE_MODELS, PRIMARY_ANOMALY_MODELS
from src.benchmark.comparison import (
    check_model_artifacts_status,
    run_multi_model_comparison,
)
from src.benchmark.data import (
    find_project_dir,
    get_comparison_dir,
    get_phase2_run_dir,
    load_benchmark_config,
)
from scripts.models.padim.export_existing import export_existing_padim

PROJECT_DIR = find_project_dir()
CFG_BENCH = load_benchmark_config(PROJECT_DIR)

STUDY_ID = os.environ.get("BENCHMARK_STUDY_ID", CFG_BENCH["study_id"])
STUDY_STATUS = CFG_BENCH.get("study_status", "pilot")
PHASE2_RUN_ID = CFG_BENCH["phase2_run_id"]
RUN_DIR = get_phase2_run_dir(PROJECT_DIR, CFG_BENCH, PHASE2_RUN_ID)
COMPARISON_DIR = get_comparison_dir(PROJECT_DIR, CFG_BENCH, study_id=STUDY_ID)

BOOTSTRAP_REPLICATES = int(CFG_BENCH.get("evaluation", {}).get("bootstrap_replicates", 1000))
SEED = int(CFG_BENCH.get("evaluation", {}).get("bootstrap_seed", 2026))
INCLUDE_CV_BASELINES_IN_PLOTS = False  # True để vẽ thêm 3 baseline CV lên cùng đồ thị ROC/PR
HEATMAP_DEVICE = os.environ.get("BENCHMARK_DEVICE", "cuda")

print(f"Study ID:               {STUDY_ID} (status={STUDY_STATUS})")
print(f"Phase 2 Run ID:         {PHASE2_RUN_ID}")
print(f"Primary Anomaly Models: {PRIMARY_ANOMALY_MODELS}")
print(f"Auxiliary CV Baselines: {CV_BASELINE_MODELS}")
print(f"Comparison Output Dir:  {COMPARISON_DIR}")
""",
        ),
        _md_cell(
            "nb04_sec1_md",
            """## 1. Kiểm tra trạng thái artifact của bốn mô hình chính

Notebook kiểm tra đủ 6 thành phần hợp đồng đầu ra (`checkpoint/`, `calibration.json`, `test_frame_scores.csv`, `coverage_by_video.csv`, `failed_frames.csv`, `protocol.json`) cho từng mô hình trong `PRIMARY_ANOMALY_MODELS`. Nếu thiếu bất kỳ mô hình hoặc file nào, notebook chỉ rõ mô hình/notebook cần chạy và dừng ngay thay vì tự ý bỏ mô hình khỏi bảng chính.
""",
        ),
        _code_cell(
            "nb04_sec1_code",
            """# Tự động xuất tham chiếu PaDiM từ Phase 2/3 nếu chưa xuất
status_initial = check_model_artifacts_status(PROJECT_DIR, CFG_BENCH, study_id=STUDY_ID)
padim_ready = bool(status_initial.loc[status_initial["model"] == "PaDiM", "ready"].iloc[0])
if not padim_ready:
    export_existing_padim(project_dir=PROJECT_DIR, study_id=STUDY_ID, verify_sample_frames=5, verbose=True)

status_df = check_model_artifacts_status(PROJECT_DIR, CFG_BENCH, study_id=STUDY_ID)
display(status_df)
if not status_df["ready"].all():
    missing_models = status_df[~status_df["ready"]][["model", "missing_artifacts", "artifact_dir"]].to_dict("records")
    raise FileNotFoundError(
        f"Chưa đủ artifact cho 4 mô hình chính. Hãy chạy notebook/script của mô hình còn thiếu: {missing_models}"
    )
""",
        ),
        _md_cell(
            "nb04_sec2_md",
            """## 2. Đối chiếu provenance, cấu hình song song và độ phủ frame ghép cặp

Tất cả bốn mô hình phải có cùng mã băm dữ liệu (`manifest_hash`, `splits_hash`, `preprocessing_hash`, `train_samples_hash`, `annotation_digest`), cùng kích thước ROI `512×256`, cùng quy tắc tô ngoài mask (`fill_rule="zero"`), cùng `primary_pooling="max"`, cùng nguồn hiệu chỉnh `val_calibration` (`quantile=0.99`), và khớp chính xác từng khóa `(video, frame_idx)` trên 3.107 frame test.
""",
        ),
        _code_cell(
            "nb04_sec2_code",
            """comparison_bundle = run_multi_model_comparison(
    project_dir=PROJECT_DIR,
    cfg_bench=CFG_BENCH,
    study_id=STUDY_ID,
    bootstrap_replicates=BOOTSTRAP_REPLICATES,
    seed=SEED,
    include_cv_baselines=True,
    output_dir=COMPARISON_DIR,
)
tables = comparison_bundle["tables"]
primary_scores = comparison_bundle["primary_scores"]
cv_scores = comparison_bundle["cv_scores"]
all_scores = comparison_bundle["all_scores"]
proto_summary = comparison_bundle["protocol_summary"]

print(proto_summary["pilot_warning"])
print(
    f"Verified paired test set: {proto_summary['n_videos']} independent videos | "
    f"{proto_summary['n_frames']} frames (positive={proto_summary['n_positive']}, negative={proto_summary['n_negative']})"
)
display(tables["primary_provenance_table"])
""",
        ),
        _md_cell(
            "nb04_sec3_md",
            """## 3. Bảng kết quả chính của bốn mô hình phát hiện dị vật (`pilot`) và khoảng tin cậy bootstrap theo video

- **Metric chính:** `auprc` (Average Precision), `auroc`, `f1`, `balanced_accuracy`, `recall_at_locked_threshold` (recall tại ngưỡng quantile 0,99 đã khóa trên `val_calibration`), `specificity`, `precision`, và `fp_per_1000_normal` (số báo nhầm trên 1.000 frame normal). Không xếp hạng bằng `accuracy` đơn lẻ do tỷ lệ frame dương/âm lệch (`prevalence = 0.6215`).
- **Paired cluster bootstrap theo video:** Lấy mẫu lại nguyên vẹn từng video (`n_videos = 25`, `bootstrap_replicates = 1000`), áp cùng danh sách video lấy mẫu cho cả bốn mô hình ở mỗi lần lặp để tính khoảng tin cậy 95% và độ chênh lệch ghép cặp so với `PaDiM`.
""",
        ),
        _code_cell(
            "nb04_sec3_code",
            """primary_cols = [
    "study_status", "model", "threshold", "n_videos", "n_frames", "n_positive", "n_negative",
    "tp", "fp", "fn", "tn", "recall_at_locked_threshold", "specificity",
    "fp_per_1000_normal", "precision", "f1", "balanced_accuracy",
    "recall_at_spec_99", "recall_at_spec_985", "auroc", "auprc", "mean_latency_ms",
]
print("=== BẢNG CHÍNH: 4 MÔ HÌNH ANOMALY DETECTION (PILOT) ===")
display(tables["primary_frame_metrics"][primary_cols].round(4))

print("=== KHOẢNG TIN CẬY 95% (PAIRED VIDEO-CLUSTER BOOTSTRAP) ===")
display(tables["primary_cluster_ci"].round(4))

print("=== CHÊNH LỆCH GHÉP CẶP SO VỚI PaDiM (PAIRED DIFFERENCES) ===")
display(tables["primary_paired_differences"][[
    "study_status", "comparison", "metric",
    "estimate", "ci95_low", "ci95_high",
    "delta_model_minus_ref", "delta_model_minus_ref_ci95_low", "delta_model_minus_ref_ci95_high",
    "n_clusters", "valid_replicates",
]].round(4))
""",
        ),
        _md_cell(
            "nb04_sec4_md",
            """## 4. Bảng phụ: Ba baseline thị giác máy tính cổ điển (`CV_Reference`, `CV_Gradient`, `CV_DoG`)

Giữ nguyên kết quả của ba baseline CV trên cùng 3.107 frame test trong bảng phụ để đối chiếu với các mô hình học biểu diễn đặc trưng sâu mà không làm lẫn "bốn mô hình anomaly chính" với các biến thể ablation của template CV.
""",
        ),
        _code_cell(
            "nb04_sec4_code",
            """if "cv_baseline_frame_metrics" in tables:
    print("=== BẢNG PHỤ: 3 BASELINE THỊ GIÁC MÁY TÍNH (PILOT) ===")
    display(tables["cv_baseline_frame_metrics"][primary_cols].round(4))
    display(tables["cv_baseline_paired_differences_vs_padim"][[
        "study_status", "comparison", "metric", "estimate", "ci95_low", "ci95_high", "n_clusters", "valid_replicates"
    ]].round(4))
""",
        ),
        _md_cell(
            "nb04_sec5_md",
            """## 5. Đường cong ROC / Precision–Recall và ma trận nhầm lẫn của bốn mô hình chính

Đường cong ROC và PR sử dụng điểm dị thường liên tục (`score`); điểm đánh dấu trên đường cong biểu diễn ngưỡng quyết định đã khóa từ `val_calibration` (chỉ để mô tả điểm vận hành thực tế, tuyệt đối không chọn lại ngưỡng mới từ đường cong test).
""",
        ),
        _code_cell(
            "nb04_sec5_code",
            """from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, precision_recall_curve, roc_curve

plot_models = list(PRIMARY_ANOMALY_MODELS)
if INCLUDE_CV_BASELINES_IN_PLOTS and cv_scores is not None:
    plot_models.extend(CV_BASELINE_MODELS)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for model in plot_models:
    part = all_scores[all_scores["model"] == model]
    fpr, tpr, _ = roc_curve(part["label"], part["score"])
    precision, recall, _ = precision_recall_curve(part["label"], part["score"])
    ls = "-" if model in PRIMARY_ANOMALY_MODELS else "--"
    lw = 2.0 if model in PRIMARY_ANOMALY_MODELS else 1.2
    axes[0].plot(fpr, tpr, linestyle=ls, linewidth=lw, label=model)
    axes[1].plot(recall, precision, linestyle=ls, linewidth=lw, label=model)

    # Đánh dấu điểm vận hành tại ngưỡng đã khóa từ val_calibration
    tp = int(((part["label"] == 1) & (part["pred"] == 1)).sum())
    fp = int(((part["label"] == 0) & (part["pred"] == 1)).sum())
    fn = int(((part["label"] == 1) & (part["pred"] == 0)).sum())
    tn = int(((part["label"] == 0) & (part["pred"] == 0)).sum())
    op_tpr = tp / max(1, tp + fn)
    op_fpr = fp / max(1, fp + tn)
    op_prec = tp / max(1, tp + fp)
    axes[0].scatter([op_fpr], [op_tpr], s=35, zorder=5)
    axes[1].scatter([op_tpr], [op_prec], s=35, zorder=5)

prevalence = float(primary_scores[primary_scores["model"] == "PaDiM"]["label"].mean())
axes[1].axhline(prevalence, color="gray", linestyle=":", label=f"Prevalence ({prevalence:.3f})")
axes[0].set(xlabel="False Positive Rate (1 - Specificity)", ylabel="True Positive Rate (Recall)", title="ROC — 3,107 Paired Test Frames (pilot)")
axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall — 3,107 Paired Test Frames (pilot)")
for ax in axes:
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2, 2, figsize=(9.5, 8))
for ax, model in zip(axes.ravel(), PRIMARY_ANOMALY_MODELS):
    part = primary_scores[primary_scores["model"] == model]
    cm = confusion_matrix(part["label"], part["pred"], labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Normal (0)", "Anomaly (1)"]).plot(
        ax=ax, colorbar=False, values_format="d"
    )
    ax.set_title(f"{model} (th={part['threshold'].iloc[0]:.3f})")
plt.tight_layout()
plt.show()
""",
        ),
        _md_cell(
            "nb04_sec6_md",
            """## 6. Phân tích theo loại dị vật, theo từng video và đối chiếu lỗi bỏ sót (FN) với PaDiM

- Khi một nhóm video/loại chỉ có một lớp nhãn (ví dụ nhóm `bình thường` chỉ có lớp âm 0, hoặc một số video dị vật chỉ có frame dương 1), các metric không xác định (`auroc`, `auprc`, hoặc `specificity`/`recall`) được giữ nguyên là `NaN` kèm cột `undefined_reason`, không ép thành `0`.
- Bảng `primary_error_overlap_vs_padim` cho biết có bao nhiêu frame dị vật bị PaDiM bỏ sót (`FN = 888`) được PatchCore, EfficientAD hoặc Reverse Distillation phát hiện thành công.
""",
        ),
        _code_cell(
            "nb04_sec6_code",
            """print("=== ĐỐI CHIẾU LỖI BỎ SÓT (FN) VÀ BÁO NHẦM (FP) SO VỚI PaDiM ===")
display(tables["primary_error_overlap_vs_padim"])

print("=== KẾT QUẢ THEO LOẠI DỊ VẬT (4 MÔ HÌNH CHÍNH) ===")
cat_cols = [
    "study_status", "model", "category", "n_videos", "n_frames", "n_positive", "n_negative",
    "tp", "fp", "fn", "tn", "recall", "specificity", "fp_per_1000_normal", "f1", "auprc", "undefined_reason",
]
display(tables["primary_by_category"][cat_cols].round(4))

print("=== CHẨN ĐOÁN THEO VIDEO (TOP LỖI FN/FP) ===")
display(
    tables["primary_by_video_diagnostic"][[
        "model", "video", "category", "split", "n_frames", "n_positive", "n_negative",
        "tp", "fp", "fn", "tn", "recall", "specificity", "undefined_reason",
    ]].sort_values(["model", "fn", "fp"], ascending=[True, False, False]).head(32)
)
""",
        ),
        _md_cell(
            "nb04_sec7_md",
            """## 7. Gallery đối chiếu trực quan cùng frame key giữa bốn mô hình chính

Hiển thị cùng một frame `(video, frame_idx)` song song trên cả bốn mô hình (`PaDiM`, `PatchCore`, `EfficientAD`, `Reverse_Distillation`) để kiểm tra trực quan các trường hợp dị vật nhỏ hoặc sát biên chai mà PaDiM bỏ sót nhưng mô hình mới bắt được (`mode="padim_fn_recovered"`). Nhiệt đồ trên ROI chỉ mang tính minh họa định tính.
""",
        ),
        _code_cell(
            "nb04_sec7_code",
            """from frame_visualization import show_paired_model_comparison_gallery

GALLERY_MODE = "padim_fn_recovered"  # "padim_fn_recovered", "all_fn", "any_fp"
GALLERY_COUNT = 4
SHOW_HEATMAP = True

fig, paired_examples = show_paired_model_comparison_gallery(
    primary_scores,
    PROJECT_DIR,
    models=PRIMARY_ANOMALY_MODELS,
    mode=GALLERY_MODE,
    count=GALLERY_COUNT,
    show_heatmap=SHOW_HEATMAP,
    device=HEATMAP_DEVICE,
    study_id=STUDY_ID,
    save_path=COMPARISON_DIR / "inspection" / f"paired_4models_{GALLERY_MODE}.png",
)
display(paired_examples)
plt.show()
""",
        ),
        _md_cell(
            "nb04_sec8_md",
            """## 8. Đánh giá 5-Fold Cross-Validation xoay vòng trên 20 video bình thường (Phương án B: `12 train_normal / 4 val_calibration / 4 test_normal`)

Để loại bỏ sự phụ thuộc vào một cách chia 4 video hiệu chỉnh cố định và đánh giá trực tiếp tỷ lệ báo động giả trên **toàn bộ 20/20 video chai bình thường độc lập (`2.713` frame ROI)**, 20 video `bình thường` được chia thành 5 nhóm rời nhau $G_1, G_2, G_3, G_4, G_5$ (mỗi nhóm 4 video theo hoán vị `seed=42` của Phase 2) và xoay vòng qua 5 Folds:
- **Mỗi Fold $k \\in \\{1..5\\}$:**
  - `train_normal`: 3 nhóm (**12 video**, lấy mẫu tối đa 40 frame/video cách nhau $\\ge 100\\text{ ms}$) để huấn luyện mô hình một lớp.
  - `val_calibration`: 1 nhóm (**4 video**) để khóa ngưỡng quyết định theo `video_mean_q99`.
  - `test_normal`: 1 nhóm (**4 video** độc lập, toàn bộ frame có nhãn thực `label = 0`).
  - `test_anomaly`: **36 video lỗi** đã xác nhận (`4.741` frame có nhãn).
- **Fold 1 trùng khớp 100%** với cách chia gốc của `phase2_run_02`.
- Kết quả xuất đồng thời 3 bảng tổng hợp:
  1. **Standard Protocol (36 video lỗi, `4.741` frame / fold):** Mean ± Std qua 5 Folds.
  2. **Extended Protocol (36 video lỗi + 4 video `test_normal` = 40 video / fold):** Mean ± Std qua 5 Folds.
  3. **Out-of-Fold (OOF) Independent Normal Videos (`20/20` video bình thường, `2.713` frame):** Độ đặc hiệu (`Specificity`) và tỷ lệ báo động giả (`FPR`) khi ghép kết quả `test_normal` độc lập của cả 5 Folds.
""",
        ),
        _code_cell(
            "nb04_sec8_code",
            """from IPython.display import Image as IPImage

kfold_std_path = COMPARISON_DIR / "kfold_summary_standard.csv"
kfold_ext_path = COMPARISON_DIR / "kfold_summary_extended.csv"
kfold_oof_path = COMPARISON_DIR / "kfold_independent_test_normal_oof.csv"
kfold_per_fold_path = COMPARISON_DIR / "kfold_per_fold_metrics_standard.csv"
kfold_plot_path = COMPARISON_DIR / "kfold_comparison_plots.png"

if kfold_std_path.is_file() and kfold_ext_path.is_file() and kfold_oof_path.is_file():
    kfold_std_df = pd.read_csv(kfold_std_path)
    kfold_ext_df = pd.read_csv(kfold_ext_path)
    kfold_oof_df = pd.read_csv(kfold_oof_path)
    kfold_pf_df = pd.read_csv(kfold_per_fold_path)

    show_cols = [
        "model", "n_folds", "threshold_mean_pm_std",
        "balanced_accuracy_mean_pm_std", "f1_mean_pm_std",
        "recall_mean_pm_std", "specificity_mean_pm_std",
        "auroc_mean_pm_std", "auprc_mean_pm_std",
    ]
    print("=== BẢNG 8.1: 5-FOLD MEAN ± STD — STANDARD BENCHMARK (36 VIDEO LỖI, 4.741 FRAME / FOLD) ===")
    display(kfold_std_df[show_cols])

    print("=== BẢNG 8.2: 5-FOLD MEAN ± STD — EXTENDED BENCHMARK (36 VIDEO LỖI + 4 VIDEO TEST_NORMAL / FOLD) ===")
    display(kfold_ext_df[show_cols])

    print("=== BẢNG 8.3: OUT-OF-FOLD (OOF) SPECIFICITY TRÊN TOÀN BỘ 20/20 VIDEO BÌNH THƯỜNG ĐỘC LẬP (2.713 FRAME) ===")
    display(kfold_oof_df[[
        "model", "oof_normal_videos", "oof_normal_frames",
        "oof_tn", "oof_fp", "oof_specificity", "oof_false_positive_rate",
        "oof_fp_per_1000_normal", "fold_specificity_mean_pm_std",
    ]])

    print("=== CHI TIẾT TỪNG FOLD (FOLD 1–5, STANDARD BENCHMARK) ===")
    display(kfold_pf_df[[
        "fold", "model", "threshold", "tp", "fp", "fn", "tn",
        "recall", "specificity", "f1", "balanced_accuracy", "auroc", "auprc",
    ]].round(4))

    if kfold_plot_path.is_file():
        display(IPImage(filename=str(kfold_plot_path)))
else:
    print("Chưa tìm thấy kết quả 5-Fold. Chạy `python -m scripts.models.run_kfold_benchmark` để tạo bảng 5-Fold.")
""",
        ),
    ]
    return _notebook_doc(cells)


def generate_all_notebooks() -> List[Path]:
    project = find_project_dir()
    nb_dir = project / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        (nb_dir / "04_frame_level_model_comparison.ipynb", build_notebook_04_comparison()),
        (nb_dir / "05_patchcore_frame_benchmark.ipynb", build_notebook_05_patchcore()),
        (nb_dir / "06_efficientad_frame_benchmark.ipynb", build_notebook_06_efficientad()),
        (nb_dir / "07_reverse_distillation_frame_benchmark.ipynb", build_notebook_07_reverse_distillation()),
    ]
    written: List[Path] = []
    for path, doc in specs:
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        written.append(path)
        print(f"Wrote notebook: {path}")
    return written


if __name__ == "__main__":
    generate_all_notebooks()
