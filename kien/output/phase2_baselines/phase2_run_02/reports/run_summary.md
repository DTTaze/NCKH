# Phase 2 Baseline Evaluation Summary — Run `phase2_run_02`

- **Status**: `pilot / pending evidence`
- **Evaluated Test Frames**: 4851
- **Primary Pooling Mode**: `max`
- **CV Bottle Threshold**: `22.504` (q=0.99)
- **PaDiM Bottle Threshold**: `20.828` (q=0.99)

## 1. Baseline Comparison (Bottle-Level)

| Model        |   Threshold | Recall (Anomaly)   | False Reject (Normal)   | Precision   |   F1-Score |   AUROC |   AUPR |   TP |   FP |   FN |   TN |   N (Inspectable Test) | Uninspectable Rate   |
|:-------------|------------:|:-------------------|:------------------------|:------------|-----------:|--------:|-------:|-----:|-----:|-----:|-----:|-----------------------:|:---------------------|
| CV_Reference |      22.504 | 28.6%              | 25.0%                   | 85.7%       |      0.429 |   0.494 |  0.837 |    6 |    1 |   15 |    3 |                     25 | 0.0%                 |
| PaDiM        |      20.828 | 100.0%             | 0.0%                    | 100.0%      |      1     |   1     |  1     |   21 |    0 |    0 |    4 |                     25 | 0.0%                 |

## 2. Category Detection Breakdown

### CV Reference Model
| Category | Status | Bottles | Inspectable | Detected | Recall / Detection Rate | Median Score | Max Score |
|---|---|---|---|---|---|---|---|
| PET+nhiều dị vật | pending_verification | 5 | 5 | 1 | 20.0% | 19.56 | 23.38 |
| bình thường | confirmed | 4 | 4 | 1 | 25.0% | 18.89 | 26.98 |
| nhỏ đỏ | pending_verification | 8 | 8 | 0 | 0.0% | 19.39 | 20.91 |
| thành chai | pending | 11 | 11 | 8 | 72.7% | 28.00 | 31.70 |
| vật thể đen | pending_verification | 8 | 8 | 5 | 62.5% | 23.66 | 27.32 |

### PaDiM Model
| Category | Status | Bottles | Inspectable | Detected | Recall / Detection Rate | Median Score | Max Score |
|---|---|---|---|---|---|---|---|
| PET+nhiều dị vật | pending_verification | 5 | 5 | 5 | 100.0% | 25.58 | 30.69 |
| bình thường | confirmed | 4 | 4 | 0 | 0.0% | 16.79 | 17.56 |
| nhỏ đỏ | pending_verification | 8 | 8 | 8 | 100.0% | 27.34 | 32.96 |
| thành chai | pending | 11 | 11 | 9 | 81.8% | 38.10 | 43.52 |
| vật thể đen | pending_verification | 8 | 8 | 8 | 100.0% | 39.10 | 43.06 |

## 3. Candidate Localization & Ablation

- Total candidates extracted (`min_area=15`): **14511**
- Total candidates in fine-fiber ablation (`min_area=1`): **37606** (+23095 components)
- **Methodological Note on Ablation**: Retaining sub-15px components demonstrates candidate retention under no area filtering. However, without pixel-level ground truth for fine fibers, this candidate expansion cannot be claimed as proven fiber detection sensitivity, as single-pixel speckles and noise are also retained.
- Detailed candidate records saved to `reports/candidates.jsonl` and `reports/candidates_ablation_min_area_1.jsonl`.

## 4. Dataset Video Coverage (52 Source Videos)

- **Total Source Videos**: 52
- **Inspectable Videos**: 52 (100.0% coverage rate)
  - Train Normal: 12 videos
  - Validation Calibration: 4 videos
  - Test Evaluation: 36 videos (4 test_normal, 21 test_anomaly, 11 unlabeled_review)
- **Uninspectable Videos**: 0 zero-ROI videos, 0 zero-mask videos.

## 5. Runtime Latency

- **Image Read / Preprocessing**: Median `6.01 ms/frame`
- **CV Reference Inference**: Median `13.39 ms/frame`, p95 `22.17 ms/frame`
- **PaDiM Inference**: Median `67.12 ms/frame`, p95 `109.35 ms/frame`

## 6. Provenance & Methodological Rigor

1. **Group-Disjoint Splits**: Split strictly by video ensures zero video/bottle leakage across train, val, and test splits.
2. **Label Roles & Pilot Status**: Labels are assigned from capture directory categories without bottle-level physical ground-truth sign-off. PaDiM's 21/21 detection rate is strictly a **pilot baseline metric** pending physical ground-truth confirmation.
3. **Independent Calibration**: Thresholds were locked entirely on 4-video normal validation split before test evaluation (CV frame exceedance rate: 0.94%, PaDiM frame exceedance rate: 1.18%).
4. **Generalization Limitation**: 4 normal test videos represent a pilot sample; actual false reject rate on diverse unobserved batches requires future large-scale untouched holdouts.
