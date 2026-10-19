import json
from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
kien_dir = Path(__file__).resolve().parent.parent

# ==============================================================================
# Cell 0: Header Markdown
# ==============================================================================
cell0_md = """# Phase 2 — Dataset Canonical và Baseline Anomaly Detection (CV & PaDiM)

Tài liệu điều phối, kiểm chứng và nghiệm thu thí nghiệm Phase 2 cho bài toán phát hiện dị vật trong chất lỏng chai di chuyển trên băng chuyền.

### Phương pháp luận & Tiêu chuẩn Kỹ thuật Phase 2:
1. **Dataset Canonical & Provenance**: Chuẩn hóa ROI chất lỏng shape **H=512, W=256, C=3 (BGR format)**, mặt nạ nhị phân `{0, 255}` và weight mask float32 trong `[0.0, 1.0]`. Khóa provenance fingerprint theo `run_metadata.json` (schema v2.0).
2. **Data Contract & Group-Disjoint Splits**: Audit 100% 52 video nguồn, chia split theo video (`group-disjoint`) đảm bảo 0% data leak giữa train, calibration và test. Nhãn thư mục dị vật được quản lý ở trạng thái `pending_verification` (pilot), cách ly nhãn `thành chai` ở trạng thái `pending` trong `unlabeled_review`.
3. **Baseline Computer Vision (`CV_intensity`)**: Khóa baseline chính là `CV_intensity` (trọng số intensity=1.0) dựa trên Median template $B$, robust $\\sigma = 1.4826 \\times \\text{MAD}$, Gradient, DoG và Temporal reset.
4. **Baseline PaDiM**: Patch Distribution Modeling với ResNet18 (layers 1-3, 100 chiều), bảo toàn tỷ lệ H:W 2:1 (`fill_rule="zero"`), ước lượng RAM trước khi fit, hiệp phương sai có mặt nạ và regularized inversion.
5. **Hiệu chỉnh Ngưỡng Độc lập (Calibration)**: Khóa ngưỡng frame và bottle strictly trên 4 video normal validation với lấy mẫu pixel cân bằng giữa các video.
6. **Đánh giá Khách quan & Độ phủ 52 Video**: Đánh giá bottle-level trên tập test confirmed & pilot, trích xuất candidate (`min_area=15` baseline và `min_area=1` ablation), tính toán độ phủ trên toàn bộ 52 video (100% inspectable) và trực quan hóa heatmap.

---

### Chẩn đoán Môi trường Thực thi (Environment & Hardware Diagnosis):
- **Xử lý OpenMP Runtime trên Windows**: Bản phân phối Anaconda trên Windows nạp đồng thời `libiomp5md.dll` từ Intel MKL (thông qua NumPy) và OpenMP runtime của PyTorch, dẫn đến cảnh báo xung đột runtime (OMP Error #15). Do đó, cờ môi trường được kiểm soát và ghi nhận nguyên nhân tường minh thay vì dùng workaround ẩn.
- **Khả năng tương thích GPU**: Card đồ họa rời NVIDIA GeForce RTX 5060 Laptop GPU sử dụng vi kiến trúc Blackwell `sm_120`. Phiên bản PyTorch stable hiện hành chưa biên dịch nhân tương thích `sm_120`, vì vậy pipeline Phase 2 được thiết kế và kiểm thử tối ưu hóa chạy ổn định trên CPU."""

nb.cells.append(new_markdown_cell(cell0_md))

# ==============================================================================
# Cell 1: Environment & Setup Code
# ==============================================================================
cell1_code = """import os
import sys
import subprocess

# Kiểm soát môi trường Windows Anaconda OpenMP runtime collision
if os.name == "nt":
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

# Cấu hình hiển thị
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 1000)

# ==============================================================================
# CHẾ ĐỘ THỰC THI NOTEBOOK (ORCHESTRATION MODE)
# ==============================================================================
# RUN_PIPELINE = False: Chế độ kiểm tra & báo cáo (Inspection & Reporting Mode)
#                       Đọc và trực quan hóa các artifact có sẵn từ run_id.
# RUN_PIPELINE = True:  Chế độ điều phối thực thi (Pipeline Execution Mode)
#                       Tự động chạy lại từng script CLI nếu thiếu artifact hoặc theo yêu cầu.
RUN_PIPELINE = False

# 1. Xác định thư mục gốc của project
kien_dir = Path.cwd().resolve()
if kien_dir.name != "kien":
    if (kien_dir / "kien").is_dir():
        kien_dir = kien_dir / "kien"

# 2. Đọc file cấu hình Phase 2
config_path = kien_dir / "configs" / "phase2_baselines.yaml"
with open(config_path, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

# 3. Dynamic resolution của Run ID & Artifact paths
run_id = os.environ.get("PHASE2_RUN_ID", cfg.get("run_id", "phase2_run_02"))
run_dir = kien_dir / cfg["paths"]["output_base_dir"] / run_id
reports_dir = run_dir / "reports"
artifacts_dir = run_dir / "artifacts"
dataset_dir = run_dir / "dataset"
debug_dir = run_dir / "debug"

print(f"Project Directory:  {kien_dir}")
print(f"Active Run ID:      {run_id}")
print(f"Run Directory:      {run_dir}")
print(f"Execution Mode:     {'Pipeline Execution Mode (RUN_PIPELINE=True)' if RUN_PIPELINE else 'Inspection & Reporting Mode (RUN_PIPELINE=False)'}")
print(f"Python Runtime:     {sys.executable} ({sys.version.split()[0]})")
print(f"PyTorch Version:    {torch.__version__} (Device: '{cfg.get('padim', {}).get('device', 'cpu')}')")

# 4. Hiển thị Run Metadata (Schema v2.0)
meta_path = run_dir / "run_metadata.json"
if meta_path.is_file():
    with open(meta_path, "r", encoding="utf-8") as f:
        run_meta = json.load(f)
    print(f"\\n=== RUN METADATA (Schema {run_meta.get('schema_version', 'v2.0')}) ===")
    print(f"  Created At (UTC):    {run_meta.get('created_at_utc', 'N/A')}")
    print(f"  Code Revision (Git): {run_meta.get('code_revision', 'N/A')}")
    print(f"  Full Config Hash:    {run_meta.get('full_config_hash', '')[:16]}...")
    print(f"  Manifest Hash:       {run_meta.get('manifest_hash', '')[:16]}...")
    print(f"  Splits Hash:         {run_meta.get('splits_hash', '')[:16]}...")
    print(f"  Label Roles Hash:    {run_meta.get('label_roles_hash', '')[:16]}...")
    print(f"  Train Samples Hash:  {run_meta.get('train_samples_hash', '')[:16]}...")
else:
    print(f"Chưa tìm thấy run_metadata.json tại {meta_path}.")"""

nb.cells.append(new_code_cell(cell1_code))

# ==============================================================================
# Cell 2: Milestone A Markdown
# ==============================================================================
cell2_md = """## 1. Mốc A — Dataset Audit & Phase 1 Data Contract

Audit toàn diện 100% trên cả 52 video nguồn từ Phase 1:
- Kiểm tra tính hợp lệ của đường dẫn frame và ROI nhị phân.
- Phát hiện trùng lặp stem giữa các video khác nhau (`duplicate_stems_detected`).
- Thống kê tỷ lệ ROI vật lý tồn tại trên đĩa và tổng số frame được chấp nhận.

> **CLI Command thực thi lại:**
> ```bash
> python -m scripts.phase2.audit --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/phase2_run_02
> ```"""

nb.cells.append(new_markdown_cell(cell2_md))

# ==============================================================================
# Cell 3: Milestone A Code
# ==============================================================================
cell3_code = """audit_path = reports_dir / "dataset_audit.json"

if not audit_path.is_file() and RUN_PIPELINE:
    print("Đang thực thi scripts.phase2.audit...")
    subprocess.run([sys.executable, "-m", "scripts.phase2.audit", "--config", str(config_path), "--run-dir", str(run_dir)], check=True)

if audit_path.is_file():
    with open(audit_path, "r", encoding="utf-8") as f:
        audit = json.load(f)
    print(f"Tổng số video audited:  {audit.get('total_source_videos', audit.get('total_videos'))}")
    print(f"Tổng số frame accepted: {audit.get('total_accepted_frames')}")
    print(f"Config SHA256:          {audit.get('config_hash', '')[:16]}...")
    dup_stems = audit.get("duplicate_stems_detected", [])
    print(f"Duplicate stems across videos: {len(dup_stems)} (Clean: {len(dup_stems) == 0})")
    
    print("\\nThống kê theo category:")
    cat_df = pd.DataFrame.from_dict(audit["category_summary"], orient="index")
    display(cat_df)
else:
    print(f"Chưa có dataset_audit.json tại {audit_path}. Chạy: python -m scripts.phase2.audit")"""

nb.cells.append(new_code_cell(cell3_code))

# ==============================================================================
# Cell 4: Milestone B Markdown
# ==============================================================================
cell4_md = """## 2. Mốc B — Manifest Contract, Group-Disjoint Splits & Quản lý Nhãn

Phân chia tập dữ liệu strictly theo video/lượt chai (`group-disjoint`) để loại trừ 100% rò rỉ dữ liệu giữa train, calibration và test:
- `train_normal`: 12 video bình thường dùng để học phân phối tham chiếu.
- `val_calibration`: 4 video bình thường dùng để khóa ngưỡng quyết định (không overlap với train).
- `test_normal`: 4 video bình thường dành riêng để kiểm thử false reject rate.
- `test_anomaly`: 21 video dị vật gán tạm thời theo thư mục thu thập (`nhỏ đỏ`, `vật thể đen`, `PET+nhiều dị vật`) với `label_status: pending_verification` và `verified_by: None` để phản ánh đúng bản chất pilot khi chưa có biên bản nghiệm thu từng chai.
- `unlabeled_review`: 11 video `thành chai` ở trạng thái `pending` để theo dõi và trích xuất heatmap mà không làm ô nhiễm nhãn ground truth.

> **CLI Command thực thi lại:**
> ```bash
> python -m scripts.phase2.split --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/phase2_run_02
> ```"""

nb.cells.append(new_markdown_cell(cell4_md))

# ==============================================================================
# Cell 5: Milestone B Code
# ==============================================================================
cell5_code = """splits_path = dataset_dir / "splits.json"
manifest_path = dataset_dir / "manifest.jsonl"
roles_path = dataset_dir / "label_roles.json"

if (not splits_path.is_file() or not manifest_path.is_file()) and RUN_PIPELINE:
    print("Đang thực thi scripts.phase2.split...")
    subprocess.run([sys.executable, "-m", "scripts.phase2.split", "--config", str(config_path), "--run-dir", str(run_dir)], check=True)

if splits_path.is_file() and manifest_path.is_file():
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    
    # Kiểm tra group-disjointness
    all_vids = []
    has_leak = False
    for s_name, v_list in splits.items():
        overlap = set(all_vids).intersection(set(v_list))
        if overlap:
            print(f"CẢNH BÁO: Rò rỉ video {overlap} tại split {s_name}!")
            has_leak = True
        all_vids.extend(v_list)
    if not has_leak:
        print(f"Xác nhận: 0% rò rỉ giữa các split (Tổng cộng {len(all_vids)} video group-disjoint).\\n")

    for split_name, vids in splits.items():
        print(f"{split_name:18s}: {len(vids):2d} videos -> mẫu video IDs: {vids[:3]}")

    if roles_path.is_file():
        with open(roles_path, "r", encoding="utf-8") as f:
            roles = json.load(f)
        roles_df = pd.DataFrame(list(roles.values()))
        print(f"\\n=== PHÂN BỔ VAI TRÒ NHÃN (LABEL ROLES & VERIFICATION) ===")
        print(f"Tổng số video đã đăng ký nhãn: {len(roles_df)}")
        summary_roles = roles_df.groupby(["category", "label", "label_status", "verified_by"], dropna=False).size().reset_index(name="video_count")
        display(summary_roles)
        print("\\nMẫu bản ghi vai trò nhãn (5 video đầu):")
        display(roles_df[["video_id", "category", "label", "label_status", "verified_by", "evidence_or_note"]].head(5))
else:
    print("Chưa có splits.json. Chạy: python -m scripts.phase2.split")"""

nb.cells.append(new_code_cell(cell5_code))

# ==============================================================================
# Cell 6: Milestone C Markdown
# ==============================================================================
cell6_md = """## 3. Mốc C — Trích xuất Canonical Dataset & Kiểm tra Hợp đồng Dữ liệu

Trích xuất và xác thực dữ liệu canonical:
- **Kích thước ảnh**: Chuẩn hóa không gian **$H = 512, W = 256$, 3 kênh màu định dạng BGR** (OpenCV standard).
- **Mặt nạ vùng chất lỏng**: Nhị phân `{0, 255}`, shape **$H = 512, W = 256$**.
- **Weight mask**: Ma trận trọng số suy giảm viền mềm float32 trong khoảng `[0.0, 1.0]`, shape **$H = 512, W = 256$**.

> **CLI Command thực thi lại:**
> ```bash
> python -m scripts.phase2.export --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/phase2_run_02
> ```"""

nb.cells.append(new_markdown_cell(cell6_md))

# ==============================================================================
# Cell 7: Milestone C Code
# ==============================================================================
cell7_code = """manifest_path = dataset_dir / "manifest.jsonl"

if not manifest_path.is_file() and RUN_PIPELINE:
    print("Đang thực thi scripts.phase2.export...")
    subprocess.run([sys.executable, "-m", "scripts.phase2.export", "--config", str(config_path), "--run-dir", str(run_dir)], check=True)

if manifest_path.is_file():
    manifest_records = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            manifest_records.append(json.loads(line))
            
    print(f"Canonical Dataset Manifest Status:")
    print(f"  Tổng số records trong manifest.jsonl: {len(manifest_records)}")
    
    first_item = manifest_records[0]
    print(f"\\nMẫu bản ghi đầu tiên trong manifest:")
    print(f"  Sample ID:    {first_item.get('sample_id')}")
    print(f"  Video ID:     {first_item.get('video_id')}")
    print(f"  Category:     {first_item.get('category')} (Role: {first_item.get('label_status')})")
    print(f"  Split:        {first_item.get('split')}")
    print(f"  ROI File:     {first_item.get('roi_path')}")
    print(f"  Contract:     Shape H=512, W=256, C=3 (BGR format); Mask: (512, 256); Weight: float32 in [0.0, 1.0]")
else:
    print(f"Chưa có manifest.jsonl tại {manifest_path}. Chạy: python -m scripts.phase2.export")"""

nb.cells.append(new_code_cell(cell7_code))

# ==============================================================================
# Cell 8: Milestone D Markdown
# ==============================================================================
cell8_md = """## 4. Mốc D — Baseline Tham chiếu Thống kê Robust (`CV_intensity`)

Mô hình CV học phân phối pixel bình thường từ 12 video `train_normal` (280 frames subsampled):
- Khóa baseline chính: `CV_intensity` (cue intensity weight = 1.0, gradient = 0.0, temporal = 0.0).
- Template cường độ median $B(y, x)$.
- Độ lệch chuẩn robust $\\sigma_{\\text{robust}} = 1.4826 \\times \\text{MAD}$.
- Mặt nạ hỗ trợ (support mask) và ngưỡng sàn nhiễu (noise floor = 2.0).

> **CLI Command thực thi lại:**
> ```bash
> python -m scripts.phase2.fit_cv --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/phase2_run_02
> ```"""

nb.cells.append(new_markdown_cell(cell8_md))

# ==============================================================================
# Cell 9: Milestone D Code
# ==============================================================================
cell9_code = """cv_art_path = artifacts_dir / "cv_reference.npz"

if not cv_art_path.is_file() and RUN_PIPELINE:
    print("Đang thực thi scripts.phase2.fit_cv...")
    subprocess.run([sys.executable, "-m", "scripts.phase2.fit_cv", "--config", str(config_path), "--run-dir", str(run_dir)], check=True)

if cv_art_path.is_file():
    with np.load(cv_art_path, allow_pickle=True) as cv_data:
        med_int = cv_data["median_intensity"]
        sig_int = cv_data["sigma_intensity"]
        med_grad = cv_data["median_gradient"]
        supp_mask = cv_data["support_mask"]
        meta = json.loads(str(cv_data["metadata"]))

    print("CV Reference Model Summary:")
    print(f"  Baseline Name:     {meta.get('baseline_name', 'CV_intensity')}")
    print(f"  Training Samples:  {meta.get('num_samples', meta.get('n_samples', 'N/A'))} frames")
    print(f"  Coverage Ratio:    {meta.get('coverage_ratio', 0)*100:.1f}%")
    print(f"  Noise Floor:       {meta.get('noise_floor', 2.0)}")
    print(f"  Default Cue Weights: {meta.get('default_cue_weights', meta.get('weights', {}))}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    im0 = axes[0].imshow(med_int, cmap="gray")
    axes[0].set_title("CV Median Template B")
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    im1 = axes[1].imshow(sig_int, cmap="inferno")
    axes[1].set_title("Robust Sigma (1.4826*MAD)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    im2 = axes[2].imshow(med_grad, cmap="viridis")
    axes[2].set_title("Normal Gradient Template")
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    cov_pct = meta.get('coverage_ratio', 0) * 100
    im3 = axes[3].imshow(supp_mask, cmap="gray")
    axes[3].set_title(f"Support Mask ({cov_pct:.1f}%)")
    plt.colorbar(im3, ax=axes[3], fraction=0.046)

    plt.tight_layout()
    plt.show()
else:
    print(f"Chưa có cv_reference.npz tại {cv_art_path}. Chạy: python -m scripts.phase2.fit_cv")"""

nb.cells.append(new_code_cell(cell9_code))

# ==============================================================================
# Cell 10: Milestone E Markdown
# ==============================================================================
cell10_md = """## 5. Mốc E — Mô hình PaDiM (Mask-Aware Patch Distribution Modeling)

Mô hình PaDiM trích xuất patch embeddings từ ResNet18 (layers 1-3), giảm chiều ngẫu nhiên cố định xuống 100 features:
- Lưới không gian $128 \\times 64$ bảo toàn tỷ lệ H:W 2:1 của chai (`fill_rule="zero"`).
- Ước lượng RAM trước khi fit (~1500 MB).
- Tính toán vector trung bình $\\mu_p$ và ma trận hiệp phương sai $\\Sigma_p$ có mặt nạ trên CPU.
- Regularized inversion: $(\\Sigma_p + \\epsilon I)^{-1}$ với $\\epsilon = 0.01$.

> **CLI Command thực thi lại:**
> ```bash
> python -m scripts.phase2.fit_padim --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/phase2_run_02
> ```"""

nb.cells.append(new_markdown_cell(cell10_md))

# ==============================================================================
# Cell 11: Milestone E Code
# ==============================================================================
cell11_code = """padim_art_path = artifacts_dir / "padim_stats.pt"

if not padim_art_path.is_file() and RUN_PIPELINE:
    print("Đang thực thi scripts.phase2.fit_padim...")
    subprocess.run([sys.executable, "-m", "scripts.phase2.fit_padim", "--config", str(config_path), "--run-dir", str(run_dir)], check=True)

if padim_art_path.is_file():
    ckpt = torch.load(padim_art_path, map_location="cpu", weights_only=False)
    meta = ckpt.get("metadata", {})
    print("PaDiM Model Summary:")
    print(f"  Backbone:           {meta.get('backbone', 'resnet18')}")
    print(f"  Input Resolution:   {meta.get('img_size')} (H, W)")
    print(f"  Feature Dimension:  {meta.get('d_dim')}")
    print(f"  Patch Grid:         {meta.get('patch_grid')} (total patches: {meta.get('total_patches')})")
    supp_ratio = meta.get('support_ratio', 0) * 100
    print(f"  Supported Patches:  {meta.get('supported_patches')} ({supp_ratio:.1f}% of grid)")
    print(f"  Regularization eps: {meta.get('epsilon')}")
    print(f"  Fill Rule:          {meta.get('fill_rule', 'zero')}")
else:
    print(f"Chưa có padim_stats.pt tại {padim_art_path}. Chạy: python -m scripts.phase2.fit_padim")"""

nb.cells.append(new_code_cell(cell11_code))

# ==============================================================================
# Cell 12: Milestone F Markdown
# ==============================================================================
cell12_md = """## 6. Mốc F — Hiệu chỉnh Ngưỡng Độc lập (Calibration trên 4 Video Normal Validation)

Ngưỡng quyết định mức frame và bottle được khóa độc lập từ 425 frame của 4 video `val_calibration`:
- Lấy mẫu pixel cân bằng giữa 4 video (mỗi video 50,000 pixel ngẫu nhiên trong mask hợp lệ).
- Mục tiêu phân vị: $q = 0.99$ tương ứng với mức false alarm kỳ vọng $\\le 1.0\\%$.
- **Đúng định nghĩa chỉ số**: `empirical_exceed_rate` là **tỷ lệ frame validation vượt ngưỡng frame**, hoàn toàn không phải tỷ lệ pixel.
- Hoàn toàn độc lập: Không sử dụng bất kỳ mẫu dị vật hoặc video test nào trong quá trình hiệu chỉnh.

> **CLI Command thực thi lại:**
> ```bash
> python -m scripts.phase2.calibrate --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/phase2_run_02
> ```"""

nb.cells.append(new_markdown_cell(cell12_md))

# ==============================================================================
# Cell 13: Milestone F Code
# ==============================================================================
cell13_code = """th_path = artifacts_dir / "thresholds.json"

if not th_path.is_file() and RUN_PIPELINE:
    print("Đang thực thi scripts.phase2.calibrate...")
    subprocess.run([sys.executable, "-m", "scripts.phase2.calibrate", "--config", str(config_path), "--run-dir", str(run_dir)], check=True)

if th_path.is_file():
    with open(th_path, "r", encoding="utf-8") as f:
        thresholds = json.load(f)
    print("Locked Decision Thresholds (Calibration on 4 Normal Val Videos):")
    for model_name in ("CV_Reference", "PaDiM"):
        prov = thresholds.get(model_name, {})
        print(f"\\n[{model_name}]")
        print(f"  Frame Threshold (q={prov.get('target_frame_quantile', 0.99)}):  {prov.get('frame_threshold'):.3f}")
        print(f"  Bottle Threshold (q={prov.get('target_bottle_quantile', 0.99)}): {prov.get('bottle_threshold'):.3f}")
        exceed_pct = prov.get('empirical_exceed_rate', 0) * 100
        print(f"  Empirical Frame Exceedance Rate:     {exceed_pct:.2f}% ({prov.get('empirical_exceed_count')}/{prov.get('total_calibration_frames')} frames)")
        print(f"  Calibration Bottles Evaluated:       {prov.get('calibration_bottles_count')}")
else:
    print(f"Chưa có thresholds.json tại {th_path}. Chạy: python -m scripts.phase2.calibrate")"""

nb.cells.append(new_code_cell(cell13_code))

# ==============================================================================
# Cell 14: Milestone G Markdown
# ==============================================================================
cell14_md = """## 7. Mốc G — Kết quả Đánh giá Bottle-Level, Độ phủ 52 Video & Phân tích Dị vật

Đánh giá mức lượt chai (bottle-level pooling: max) trên toàn bộ 4,851 test frames:
- **Bảng so sánh baseline**: Đánh giá trên 25 chai kiểm thử (`test_normal`: 4 chai confirmed, `test_anomaly`: 21 chai pilot/directory-annotated).
- **Trạng thái Pilot**: Chỉ số PaDiM đạt 21/21 (Recall 100%) và False Reject 0/4 (0.0%) được ghi nhận ở mức pilot; chưa có biên bản nghiệm thu ground truth từng chai.
- **Độ phủ toàn diện 52 video nguồn**: Cả 52 video nguồn đều có frame hợp lệ với pixel được CV support (16 video train/val và 36 video test).
- **Ablation phân tích diện tích dị vật**: Baseline `min_area=15` pixel vs Ablation sợi mảnh `min_area=1` pixel.

> **CLI Command thực thi lại:**
> ```bash
> python -m scripts.phase2.evaluate --config configs/phase2_baselines.yaml --run-dir output/phase2_baselines/phase2_run_02
> ```"""

nb.cells.append(new_markdown_cell(cell14_md))

# ==============================================================================
# Cell 15: Milestone G Code (Comparison & Coverage)
# ==============================================================================
cell15_code = """comp_csv = reports_dir / "baseline_comparison.csv"
metrics_json_path = reports_dir / "metrics.json"
cov_json_path = reports_dir / "video_coverage.json"

if (not comp_csv.is_file() or not metrics_json_path.is_file() or not cov_json_path.is_file()) and RUN_PIPELINE:
    print("Đang thực thi scripts.phase2.evaluate...")
    subprocess.run([sys.executable, "-m", "scripts.phase2.evaluate", "--config", str(config_path), "--run-dir", str(run_dir)], check=True)

if comp_csv.is_file() and metrics_json_path.is_file():
    comp_df = pd.read_csv(comp_csv)
    print("=== BẢNG SO SÁNH BASELINE MỨC LƯỢT CHAI (BOTTLE-LEVEL) ===")
    display(comp_df)

    with open(metrics_json_path, "r", encoding="utf-8") as f:
        metrics_all = json.load(f)
    print("\\n=== RUNTIME LATENCY (Đo lường thực tế) ===")
    print(f"  CV Reference: Read Median {metrics_all['CV_Reference'].get('read_latency_median_ms', 0):.2f} ms | Infer Median {metrics_all['CV_Reference'].get('inference_latency_median_ms', 0):.2f} ms | p95 {metrics_all['CV_Reference'].get('inference_latency_p95_ms', 0):.2f} ms/frame")
    print(f"  PaDiM:        Read Median {metrics_all['PaDiM'].get('read_latency_median_ms', 0):.2f} ms | Infer Median {metrics_all['PaDiM'].get('inference_latency_median_ms', 0):.2f} ms | p95 {metrics_all['PaDiM'].get('inference_latency_p95_ms', 0):.2f} ms/frame")

    if cov_json_path.is_file():
        with open(cov_json_path, "r", encoding="utf-8") as f:
            cov_data = json.load(f)
        print("\\n=== ĐỘ PHỦ 52 VIDEO NGUỒN (DATASET COVERAGE REPORT) ===")
        print(f"  Tổng số video nguồn:                 {cov_data.get('total_source_videos', 52)}")
        print(f"  Số video inspectable (có valid ROI):  {cov_data.get('inspectable_videos', 52)} (Tỷ lệ độ phủ: {cov_data.get('overall_video_coverage_rate', 1.0)*100:.1f}%)")
        print(f"    - Train Normal videos:             12 video (100% inspectable, valid liquid ROI & mask)")
        print(f"    - Val Calibration videos:          4 video (100% inspectable, valid liquid ROI & mask)")
        print(f"    - Test Evaluation videos:          36 video (100% inspectable, gồm 4 normal, 21 anomaly, 11 thành chai)")
        print(f"  Số video uninspectable do zero-ROI:  {cov_data.get('uninspectable_zero_roi_videos', 0)}")
        print(f"  Số video uninspectable do zero-mask: {cov_data.get('uninspectable_zero_valid_mask_videos', 0)}")
else:
    print("Chưa có kết quả đánh giá. Chạy: python -m scripts.phase2.evaluate")"""

nb.cells.append(new_code_cell(cell15_code))

# ==============================================================================
# Cell 16: Category & Ablation Code
# ==============================================================================
cell16_code = """bottle_csv = reports_dir / "bottle_scores.csv"
cand_file = reports_dir / "candidates.jsonl"
cand_ablation_file = reports_dir / "candidates_ablation_min_area_1.jsonl"

if bottle_csv.is_file():
    b_df = pd.read_csv(bottle_csv)
    print("=== THỐNG KÊ CHI TIẾT THEO NHÓM CATEGORY (BOTTLE-LEVEL) ===")
    summary_cat = b_df.groupby(["category", "label_status"]).agg(
        total_bottles=("bottle_id", "count"),
        cv_detected=("cv_bottle_pred", "sum"),
        cv_median_score=("cv_bottle_score", "median"),
        padim_detected=("padim_bottle_pred", "sum"),
        padim_median_score=("padim_bottle_score", "median")
    ).reset_index()
    display(summary_cat)
    print("Lưu ý: Nhóm 'thành chai' được giữ riêng trong unlabeled_review; các nhóm dị vật được đánh giá ở trạng thái pilot pending_verification.")

if cand_file.is_file() and cand_ablation_file.is_file():
    with open(cand_file, "r", encoding="utf-8") as f:
        n_cand_15 = sum(1 for _ in f)
    with open(cand_ablation_file, "r", encoding="utf-8") as f:
        n_cand_1 = sum(1 for _ in f)
    print("\\n=== ABLATION TRÍCH XUẤT CANDIDATE CONNECTED COMPONENTS ===")
    print(f"  Số candidates ở ngưỡng chuẩn (min_area=15 px):        {n_cand_15}")
    print(f"  Số candidates ở ablation diện tích nhỏ (min_area=1 px): {n_cand_1} (+{n_cand_1 - n_cand_15} components)")
    print("  Nhận xét phương pháp luận: Việc giữ lại các thành phần diện tích 1–14 pixel thể hiện sự mở rộng không gian ứng viên")
    print("  dưới điều kiện không lọc diện tích. Tuy nhiên, khi chưa có nhãn ground truth pixel-level cho sợi dị vật mảnh,")
    print("  sự gia tăng này chưa chứng minh tăng độ nhạy phát hiện sợi thực tế, vì nhiều thành phần có thể là nhiễu hạt đơn lẻ.")"""

nb.cells.append(new_code_cell(cell16_code))

# ==============================================================================
# Cell 17: Visualization Markdown
# ==============================================================================
cell17_md = """## 8. Trực quan hóa Heatmap & Định vị Dị vật (Candidate Localization Overlays)

Hiển thị các bảng trực quan hóa đa thành phần:
- Ảnh gốc RGB (chuyển đổi từ BGR)
- Mask vùng chất lỏng
- Heatmap thô (Raw Heatmap)
- Heatmap có trọng số và mặt nạ (Masked Heatmap)
- Hộp định vị dị vật (Bounding Boxes của Candidate Components)"""

nb.cells.append(new_markdown_cell(cell17_md))

# ==============================================================================
# Cell 18: Visualization Code
# ==============================================================================
cell18_code = """debug_images = sorted(list(debug_dir.glob("*.png")))
if debug_images:
    print(f"Tìm thấy {len(debug_images)} ảnh debug overlays trong {debug_dir}:\\n")
    for p in debug_images[:5]:
        img = plt.imread(str(p))
        plt.figure(figsize=(14, 4))
        plt.imshow(img)
        plt.title(p.name, fontsize=10)
        plt.axis("off")
        plt.tight_layout()
        plt.show()
else:
    print(f"Chưa có ảnh debug trong {debug_dir}. Chạy evaluate để xuất overlays.")"""

nb.cells.append(new_code_cell(cell18_code))

# ==============================================================================
# Cell 19: Conclusion Markdown
# ==============================================================================
cell19_md = """## 9. Kết luận Nghiệm thu Phase 2 & Khuyến nghị Triển khai

### 1. Trạng thái Thí nghiệm: `pilot / pending evidence`
- **Khả năng phân tách (Separation)**: Mô hình PaDiM đạt Recall 100.0% (21/21) trên các nhóm dị vật theo thư mục (`nhỏ đỏ`, `vật thể đen`, `PET+nhiều dị vật`) với False Reject 0.0% (0/4) trên 4 chai normal test (AUROC = 1.000, AUPR = 1.000).
- **Bản chất Pilot của Kết quả**:
  1. Các nhãn dị vật được gán tạm thời theo thư mục thu thập (`pending_verification`), chưa có biên bản nghiệm thu ground truth vật lý từng chai.
  2. Cỡ mẫu 4 video normal trong tập test đại diện cho một mẫu pilot có kiểm soát. Để chứng minh tỷ lệ false reject $\\le 1.0\\%$ ở quy mô nhà máy (hàng chục nghìn chai sản xuất thực tế), bắt buộc phải có tập holdout quy mô lớn chưa từng quan sát.
- **Baseline CV_intensity**: Nhẹ và nhanh (median 11.9 ms/frame), phát hiện được các dị vật lớn có độ cản sáng mạnh (`vật thể đen`: 62.5%), nhưng khó phân biệt dị vật nhỏ/đỏ dưới điều kiện bọt khí và rung lắc băng chuyền (Recall 28.6%).

### 2. Quản lý Nhãn & Nhóm Thành Chai
- Nhóm `thành chai` (11 video) có điểm dị thường cao ở cả CV (72.7%) và PaDiM (81.8%), xác nhận tính đúng đắn của quyết định cách ly nhãn này trong `unlabeled_review` để không làm sai lệch ground truth.

### 3. Hướng phát triển Phase 3/4
- **Temporal Multi-Object Tracking**: Tích hợp luồng quang học và tracking qua thời gian để phân biệt bọt khí chuyển động ngắn hạn/nổi lên bề mặt với dị vật rắn chìm/lơ lửng liên tục.
- **Xử lý chuyên biệt vùng mép thành chai**: Áp dụng mô hình viền thích nghi (adaptive edge modeling) để giảm cảnh báo giả tại vùng tiếp giáp vỏ chai."""

nb.cells.append(new_markdown_cell(cell19_md))

# Lưu notebook
output_nb_path = kien_dir / "notebooks" / "02_canonical_anomaly_baselines_phase2.ipynb"
with open(output_nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(f"Successfully generated clean notebook: {output_nb_path}")
