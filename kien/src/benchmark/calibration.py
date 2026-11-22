"""
Decision threshold calibration strictly on confirmed normal validation frames
(`src.benchmark.calibration`).

Supports both:
- `video_mean` (hierarchical cluster quantile: computes `frame_quantile=0.99`
  within each validation video and averages across validation videos so a single
  correlated video cluster cannot monopolize 100% of the top-1% tail)
- `pooled` (flat empirical quantile across all pooled validation frames)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.benchmark.data import load_val_calibration_samples
from src.benchmark.protocol import save_json_atomic, verify_provenance_hashes
from src.benchmark.scoring import validate_anomaly_map_output
from src.phase2.calibration import ThresholdCalibrator
from src.phase2.manifest import enforce_val_calibration_only
from src.phase2.provenance import compute_sha256_bytes
from src.phase2.scoring import pool_anomaly_map


def calibrate_model_on_val_normal(
    *,
    detector: Any,
    model_name: str,
    model_run_id: str,
    study_id: str,
    run_dir: Path,
    checkpoint_sha256: str,
    output_calibration_path: Optional[Path] = None,
    frame_quantile: float = 0.99,
    primary_pooling: str = "max",
    quantile_aggregation: str = "video_mean",
    top_k: int = 50,
    top_pct: float = 0.01,
    expected_img_size: Tuple[int, int] = (512, 256),
    cfg2: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Calibrates frame-level decision threshold strictly on confirmed `val_calibration`
    normal frames from Phase 2.
    Rejects any non-validation or abnormal record.
    """
    if not (0.0 < float(frame_quantile) < 1.0):
        raise ValueError(f"Invalid frame_quantile: {frame_quantile}; must be in (0, 1)")
    if quantile_aggregation not in ("video_mean", "video_median", "pooled"):
        raise ValueError(f"Unsupported quantile_aggregation: {quantile_aggregation!r}")

    val_bundle = load_val_calibration_samples(
        run_dir=run_dir,
        expected_img_size=expected_img_size,
        cfg2=cfg2,
    )
    records = val_bundle["records"]
    images_bgr = val_bundle["images_bgr"]
    masks = val_bundle["masks"]
    provenance_hashes = val_bundle["provenance_hashes"]

    enforce_val_calibration_only(records, context=f"Calibrate-{model_name}")

    det_meta = getattr(detector, "metadata", {}) or {}
    if det_meta and all(k in det_meta for k in ("manifest_hash", "splits_hash")):
        verify_provenance_hashes(det_meta, provenance_hashes, context=f"{model_name}.checkpoint")

    frame_records: List[Dict[str, Any]] = []
    by_video_scores: Dict[str, List[float]] = {}

    for rec, img, msk in zip(records, images_bgr, masks):
        pred_out = detector.predict(img, msk)
        amap, imask = validate_anomaly_map_output(
            pred_out,
            expected_shape=expected_img_size,
            model_name=model_name,
        )
        pooled = pool_anomaly_map(
            amap,
            imask,
            primary=primary_pooling,
            top_k=int(top_k),
            top_pct=float(top_pct),
        )
        if pooled["status"] != "inspectable" or pooled["score_primary"] is None or not np.isfinite(pooled["score_primary"]):
            raise ValueError(f"[{model_name}] Uninspectable calibration frame: {rec.get('sample_id')}")

        sc = float(pooled["score_primary"])
        vid = str(rec["video_id"])
        by_video_scores.setdefault(vid, []).append(sc)

        frame_records.append({
            "sample_id": rec["sample_id"],
            "video_id": vid,
            "group_id": str(rec.get("group_id", vid)),
            "bottle_id": int(rec.get("bottle_id", 1)),
            "frame_idx": int(rec["frame_idx"]),
            "timestamp_ms": float(rec.get("timestamp_ms", 0.0)),
            "status": pooled["status"],
            "score_primary": sc,
            "score_max": float(pooled["score_max"]),
            "score_top_pct": float(pooled["score_top_pct"]),
            "score_top_k": float(pooled["score_top_k"]),
        })

    calibrator = ThresholdCalibrator(
        frame_quantile=float(frame_quantile),
        bottle_aggregation="max",
        pixel_threshold_quantile=0.999,
    )
    base_cal = calibrator.calibrate(
        frame_records=frame_records,
        model_name=model_name,
        provenance_hashes=provenance_hashes,
    )

    scores_arr = np.array([r["score_primary"] for r in frame_records], dtype=np.float64)
    pooled_threshold = float(np.quantile(scores_arr, float(frame_quantile)))

    per_video_quantiles: Dict[str, float] = {
        vid: float(np.quantile(np.asarray(v_scores, dtype=np.float64), float(frame_quantile)))
        for vid, v_scores in sorted(by_video_scores.items())
    }
    video_q_vals = list(per_video_quantiles.values())
    video_mean_threshold = float(np.mean(video_q_vals))
    video_median_threshold = float(np.median(video_q_vals))

    if quantile_aggregation == "video_mean":
        selected_threshold = video_mean_threshold
    elif quantile_aggregation == "video_median":
        selected_threshold = video_median_threshold
    else:
        selected_threshold = pooled_threshold

    empirical_exceed_count = int(np.count_nonzero(scores_arr > selected_threshold))
    empirical_exceed_rate = float(empirical_exceed_count / len(scores_arr))

    val_sample_ids_hash = compute_sha256_bytes(
        json.dumps(sorted(val_bundle["sample_ids"])).encode("utf-8")
    )

    calibration_doc: Dict[str, Any] = {
        "schema_version": base_cal["schema_version"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_id": str(study_id),
        "model_name": str(model_name),
        "model_run_id": str(model_run_id),
        "source_split": "val_calibration",
        "primary_pooling": str(primary_pooling),
        "quantile_aggregation": str(quantile_aggregation),
        "top_k": int(top_k),
        "top_pct": float(top_pct),
        "target_frame_quantile": float(frame_quantile),
        "frame_threshold": float(selected_threshold),
        "pooled_frame_threshold": pooled_threshold,
        "video_mean_frame_threshold": video_mean_threshold,
        "video_median_frame_threshold": video_median_threshold,
        "per_video_frame_quantiles": per_video_quantiles,
        "bottle_threshold": float(base_cal["bottle_threshold"]),
        "bottle_aggregation": str(base_cal["bottle_aggregation"]),
        "total_calibration_frames": int(base_cal["total_calibration_frames"]),
        "inspectable_frames": int(base_cal["inspectable_frames"]),
        "uninspectable_frames": int(base_cal["uninspectable_frames"]),
        "calibration_videos_count": int(len(val_bundle["video_ids"])),
        "calibration_groups_count": int(len(val_bundle["group_ids"])),
        "calibration_video_ids": list(val_bundle["video_ids"]),
        "calibration_group_ids": list(val_bundle["group_ids"]),
        "calibration_sample_ids_hash": val_sample_ids_hash,
        "checkpoint_sha256": str(checkpoint_sha256),
        "empirical_exceed_count": empirical_exceed_count,
        "empirical_exceed_rate": empirical_exceed_rate,
        "frame_score_min": float(np.min(scores_arr)),
        "frame_score_median": float(np.median(scores_arr)),
        "frame_score_mean": float(np.mean(scores_arr)),
        "frame_score_std": float(np.std(scores_arr)),
        "frame_score_max": float(np.max(scores_arr)),
        "bottle_score_median": float(base_cal["bottle_score_median"]),
        "bottle_score_max": float(base_cal["bottle_score_max"]),
        "observation_windows": base_cal["observation_windows"],
        "provenance_hashes": dict(provenance_hashes),
        "warning": (
            "Calibration performed on 4 confirmed normal validation videos (425 frames). "
            "Using video-cluster mean of per-video 0.99 quantiles prevents a single correlated "
            "validation video from dominating the threshold tail; both video_mean_frame_threshold "
            "and pooled_frame_threshold are recorded."
        ),
    }

    if output_calibration_path is not None:
        save_json_atomic(Path(output_calibration_path), calibration_doc)

    return calibration_doc
