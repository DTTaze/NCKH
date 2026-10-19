# Phase 2 Baseline Evaluation Summary — Run `phase2_run_01`

- **Evaluated Test Frames**: 4851
- **Primary Pooling Mode**: `max`
- **CV Bottle Threshold**: `22.504` (q=0.99)
- **PaDiM Bottle Threshold**: `20.828` (q=0.99)

## 1. Baseline Comparison (Bottle-Level)

| Model        |   Threshold | Recall (Anomaly)   | False Reject (Normal)   | Precision   |   F1-Score |   AUROC |   AUPR |   TP |   FP |   FN |   TN | Uninspectable Rate   |
|:-------------|------------:|:-------------------|:------------------------|:------------|-----------:|--------:|-------:|-----:|-----:|-----:|-----:|:---------------------|
| CV_Reference |     22.5044 | 28.6%              | 25.0%                   | 85.7%       |      0.429 |   0.494 |  0.837 |    6 |    1 |   15 |    3 | 0.0%                 |
| PaDiM        |     20.828  | 100.0%             | 0.0%                    | 100.0%      |      1     |   1     |  1     |   21 |    0 |    0 |    4 | 0.0%                 |

## 2. Category Detection Breakdown

### CV Reference Model
| Category | Bottles | Inspectable | Detected | Recall / Detection Rate | Median Score | Max Score |
|---|---|---|---|---|---|---|
| PET+nhiều dị vật | 5 | 5 | 1 | 20.0% | 19.56 | 23.38 |
| bình thường | 4 | 4 | 1 | 25.0% | 18.89 | 26.98 |
| nhỏ đỏ | 8 | 8 | 0 | 0.0% | 19.39 | 20.91 |
| thành chai | 11 | 11 | 8 | 72.7% | 28.00 | 31.70 |
| vật thể đen | 8 | 8 | 5 | 62.5% | 23.66 | 27.32 |

### PaDiM Model
| Category | Bottles | Inspectable | Detected | Recall / Detection Rate | Median Score | Max Score |
|---|---|---|---|---|---|---|
| PET+nhiều dị vật | 5 | 5 | 5 | 100.0% | 25.58 | 30.69 |
| bình thường | 4 | 4 | 0 | 0.0% | 16.79 | 17.56 |
| nhỏ đỏ | 8 | 8 | 8 | 100.0% | 27.34 | 32.96 |
| thành chai | 11 | 11 | 9 | 81.8% | 38.10 | 43.52 |
| vật thể đen | 8 | 8 | 8 | 100.0% | 39.10 | 43.06 |

## 3. Runtime Latency

- **CV Reference**: Median `9.36 ms/frame`, p95 `23.95 ms/frame`
- **PaDiM**: Median `70.92 ms/frame`, p95 `124.38 ms/frame`

## 4. Key Findings & Observations

1. **Data Leak Prevention**: Splitting was performed strictly group-disjointly by video id with 42 seed.
2. **Honest Label Provenance**: Metrics reflect confirmed bottles. Unconfirmed and difficult cases (`thành chai`) are tracked separately in review split.
3. **Threshold Calibration**: Thresholds were derived entirely on the 4-video normal calibration split before evaluating test sets.
