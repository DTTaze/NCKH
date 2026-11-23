"""
Anomaly map validation, pooling, frame-level decision scoring, and full test-set
scoring engine (`src.benchmark.scoring`).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.benchmark.data import (
    build_test_evaluation_plan,
    iter_video_reconstructed_rois,
    load_phase2_dataset_bundle,
)
from src.benchmark.protocol import (
    REQUIRED_COVERAGE_COLUMNS,
    REQUIRED_FAILURE_COLUMNS,
    REQUIRED_SCORE_COLUMNS,
    build_protocol_record,
    compute_annotations_digest,
    save_json_atomic,
    validate_scores_dataframe,
)
from src.phase2.provenance import compute_sha256_file
from src.phase2.scoring import pool_anomaly_map


def validate_anomaly_map_output(
    pred_out: Dict[str, Any],
    expected_shape: Tuple[int, int] = (512, 256),
    model_name: str = "Model",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Validates that `detector.predict(roi_bgr, valid_mask)` returns a finite float32
    canonical-resolution anomaly map and binary inspectable mask, with outside-mask
    pixels zeroed before pooling.
    """
    if "anomaly_map" not in pred_out or "inspectable_mask" not in pred_out:
        raise ValueError(f"[{model_name}] predict() output must contain 'anomaly_map' and 'inspectable_mask'")

    amap = np.asarray(pred_out["anomaly_map"], dtype=np.float32)
    imask = np.asarray(pred_out["inspectable_mask"], dtype=np.uint8)
    expected_hw = (int(expected_shape[0]), int(expected_shape[1]))

    if amap.shape != expected_hw:
        raise ValueError(f"[{model_name}] anomaly_map shape {amap.shape} != expected {expected_hw}")
    if imask.shape != expected_hw:
        raise ValueError(f"[{model_name}] inspectable_mask shape {imask.shape} != expected {expected_hw}")
    if not np.all(np.isfinite(amap)):
        raise ValueError(f"[{model_name}] Non-finite values (NaN/Inf) in anomaly_map")

    # Enforce zero outside inspectable mask
    outside = imask == 0
    if np.any(amap[outside] != 0.0):
        amap = amap.copy()
        amap[outside] = 0.0

    return amap, imask


def score_anomaly_map(
    anomaly_map: np.ndarray,
    inspectable_mask: np.ndarray,
    threshold: float,
    primary_pooling: str = "max",
    top_k: int = 50,
    top_pct: float = 0.01,
    expected_shape: Tuple[int, int] = (512, 256),
    model_name: str = "Model",
) -> Dict[str, Any]:
    """
    Pools a validated anomaly map over `inspectable_mask > 0` and computes
    continuous `score` and binary decision `pred = int(score >= threshold)`.
    """
    amap, imask = validate_anomaly_map_output(
        {"anomaly_map": anomaly_map, "inspectable_mask": inspectable_mask},
        expected_shape=expected_shape,
        model_name=model_name,
    )
    if not np.isfinite(float(threshold)):
        raise ValueError(f"[{model_name}] Non-finite decision threshold: {threshold}")

    pooled = pool_anomaly_map(
        amap,
        imask,
        primary=primary_pooling,
        top_k=int(top_k),
        top_pct=float(top_pct),
    )
    score = pooled.get("score_primary")
    if pooled.get("status") != "inspectable" or score is None or not np.isfinite(float(score)):
        raise ValueError(f"[{model_name}] Frame has no inspectable pixels or produced non-finite pooled score")

    score_f = float(score)
    thresh_f = float(threshold)
    pred = int(score_f >= thresh_f)

    return {
        "score": score_f,
        "threshold": thresh_f,
        "pred": pred,
        "score_max": float(pooled["score_max"]),
        "score_top_pct": float(pooled["score_top_pct"]),
        "score_top_k": float(pooled["score_top_k"]),
        "inspectable_pixels": int(pooled["valid_pixel_count"]),
        "mask_coverage": float(pooled["mask_coverage"]),
    }


def _uses_cuda(detector: Any) -> bool:
    dev = getattr(detector, "device", None)
    if dev is None:
        return False
    return "cuda" in str(dev).lower() and torch.cuda.is_available()


def predict_with_latency(
    detector: Any,
    roi_bgr: np.ndarray,
    valid_mask: np.ndarray,
) -> Tuple[Dict[str, Any], float]:
    """
    Executes `detector.predict(roi_bgr, valid_mask)` and measures wall-clock latency in ms,
    synchronizing CUDA before and after when running on a GPU.
    """
    use_sync = _uses_cuda(detector)
    if use_sync:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = detector.predict(roi_bgr, valid_mask)
    if use_sync:
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return out, float(latency_ms)


def score_test_dataset(
    *,
    detector: Any,
    model_name: str,
    model_run_id: str,
    study_id: str,
    study_status: str,
    project_dir: Path,
    run_dir: Path,
    cfg_bench: Dict[str, Any],
    cfg2: Dict[str, Any],
    model_config: Dict[str, Any],
    calibration: Dict[str, Any],
    calibration_path: Path,
    checkpoint_sha256: str,
    artifact_dir: Path,
    max_frames: Optional[int] = None,
    use_roi_cache: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Scores all eligible test frames for a fitted and calibrated model adapter,
    writing `test_frame_scores.csv`, `coverage_by_video.csv`, `failed_frames.csv`,
    and `protocol.json` into `artifact_dir`.
    """
    project_dir = Path(project_dir).resolve()
    run_dir = Path(run_dir).resolve()
    artifact_dir = Path(artifact_dir).resolve()
    artifact_dir.mkdir(parents=True, exist_ok=True)

    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    provenance_hashes = bundle["provenance_hashes"]
    preprocessing_hash = str(provenance_hashes.get("preprocessing_hash", ""))

    proto_cfg = cfg_bench.get("protocol", {})
    cal_cfg = cfg_bench.get("calibration", {})
    expected_hw = tuple(proto_cfg.get("input_size", [512, 256]))
    fill_rule = str(model_config.get("fill_rule", proto_cfg.get("fill_rule", "zero")))
    primary_pooling = str(calibration.get("primary_pooling", cal_cfg.get("primary_pooling", "max")))
    frame_quantile = float(calibration.get("target_frame_quantile", cal_cfg.get("frame_quantile", 0.99)))
    top_k = int(cal_cfg.get("top_k", 50))
    top_pct = float(cal_cfg.get("top_pct", 0.01))
    threshold = float(calibration["frame_threshold"])

    cache_root: Optional[Path] = None
    if use_roi_cache:
        rel_cache = cfg_bench.get("paths", {}).get("roi_cache_dir", "cache/benchmark_test_rois")
        cache_root = Path(rel_cache)
        if not cache_root.is_absolute():
            cache_root = project_dir / cache_root

    eval_plan = build_test_evaluation_plan(
        project_dir=project_dir,
        run_dir=run_dir,
        cfg2=cfg2,
        include_unverified=False,
        include_train_val=False,
    )
    per_video = eval_plan["per_video"]
    plan = eval_plan["plan"]

    # Warmup pass with dummy canonical ROI & mask before measuring latency
    dummy_roi = np.zeros((expected_hw[0], expected_hw[1], 3), dtype=np.uint8)
    dummy_mask = np.full((expected_hw[0], expected_hw[1]), 255, dtype=np.uint8)
    for _ in range(2):
        _ = detector.predict(dummy_roi, dummy_mask)
    if _uses_cuda(detector):
        torch.cuda.synchronize()

    if verbose:
        total_sel = sum(s["selected"] for _, _, s in plan)
        print(
            f"[{model_name}] Scoring {total_sel} test frames across {len(plan)} eligible test videos "
            f"(device={getattr(detector, 'device', 'cpu')}, threshold={threshold:.4f})"
        )

    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []
    processed = 0
    started_all = time.perf_counter()

    for key, doc, summary in plan:
        if max_frames is not None and processed >= max_frames:
            break
        v_start = time.perf_counter()
        for idx, ann, roi, mask, err in iter_video_reconstructed_rois(
            doc,
            expected_img_size=expected_hw,
            cache_root=cache_root,
            preprocessing_hash=preprocessing_hash,
        ):
            if max_frames is not None and processed >= max_frames:
                break
            processed += 1
            if err is not None or roi is None or mask is None:
                summary["errors"] += 1
                failures.append({"video": doc["rel"], "frame_idx": int(idx), "reason": str(err or "missing_roi")})
                continue

            try:
                pred_out, latency_ms = predict_with_latency(detector, roi, mask)
                scored = score_anomaly_map(
                    pred_out["anomaly_map"],
                    pred_out["inspectable_mask"],
                    threshold=threshold,
                    primary_pooling=primary_pooling,
                    top_k=top_k,
                    top_pct=top_pct,
                    expected_shape=expected_hw,
                    model_name=model_name,
                )
                results.append({
                    "model": model_name,
                    "video": doc["rel"],
                    "frame_idx": int(idx),
                    "timestamp_ms": ann.get("timestamp_ms"),
                    "category": doc["rel"].split("/")[0],
                    "label": int(ann["label"]),
                    "split": summary["split"],
                    "score": scored["score"],
                    "threshold": scored["threshold"],
                    "pred": scored["pred"],
                    "score_max": scored["score_max"],
                    "score_top_pct": scored["score_top_pct"],
                    "score_top_k": scored["score_top_k"],
                    "inspectable_pixels": scored["inspectable_pixels"],
                    "mask_coverage": scored["mask_coverage"],
                    "latency_ms": round(latency_ms, 4),
                    "split_match_method": summary["split_match_method"],
                    "preprocess_matches_phase2": bool(summary["preprocess_matches_phase2"]),
                    "annotation_file": str(doc["json_path"]),
                })
                summary["scored"] += 1
            except Exception as exc:
                summary["errors"] += 1
                failures.append({"video": doc["rel"], "frame_idx": int(idx), "reason": str(exc)})

        if verbose:
            elapsed_v = time.perf_counter() - v_start
            print(
                f"  {doc['rel']} [{summary['split']}]: {summary['scored']}/{summary['selected']} scored, "
                f"{summary['errors']} errors ({elapsed_v:.2f}s)"
            )

    runtime_seconds = time.perf_counter() - started_all

    scores_df = pd.DataFrame(results, columns=list(REQUIRED_SCORE_COLUMNS))
    if not scores_df.empty:
        scores_df = scores_df.sort_values(["model", "video", "frame_idx"]).reset_index(drop=True)
        validate_scores_dataframe(scores_df, expected_model=model_name, expected_threshold=threshold)

    coverage_df = pd.DataFrame(per_video, columns=list(REQUIRED_COVERAGE_COLUMNS))
    failed_df = pd.DataFrame(failures, columns=list(REQUIRED_FAILURE_COLUMNS))

    scores_path = artifact_dir / "test_frame_scores.csv"
    cov_path = artifact_dir / "coverage_by_video.csv"
    fail_path = artifact_dir / "failed_frames.csv"
    proto_path = artifact_dir / "protocol.json"

    scores_df.to_csv(scores_path, index=False, encoding="utf-8-sig")
    coverage_df.to_csv(cov_path, index=False, encoding="utf-8-sig")
    failed_df.to_csv(fail_path, index=False, encoding="utf-8-sig")

    annotation_digest = compute_annotations_digest(eval_plan["annotations_dir"])
    cal_sha = compute_sha256_file(calibration_path)
    scores_sha = compute_sha256_file(scores_path)

    protocol_rec = build_protocol_record(
        study_id=study_id,
        study_status=study_status,
        model_name=model_name,
        model_run_id=model_run_id,
        phase2_run_id=str(bundle["run_meta"].get("run_id", "phase2_run_02")),
        provenance_hashes=provenance_hashes,
        annotation_digest=annotation_digest,
        model_config=model_config,
        checkpoint_sha256=checkpoint_sha256,
        calibration_sha256=cal_sha,
        scores_sha256=scores_sha,
        device=str(getattr(detector, "device", "cpu")),
        dtype="float32",
        input_size=expected_hw,
        fill_rule=fill_rule,
        primary_pooling=primary_pooling,
        frame_quantile=frame_quantile,
        threshold=threshold,
        threshold_source=str(calibration.get("source_split", "val_calibration")),
        n_test_videos=int(len(plan)),
        n_test_frames=int(len(scores_df)),
        n_failed_frames=int(len(failed_df)),
        runtime_seconds=runtime_seconds,
        extra_metadata={
            "mean_latency_ms": float(scores_df["latency_ms"].mean()) if not scores_df.empty else None,
            "median_latency_ms": float(scores_df["latency_ms"].median()) if not scores_df.empty else None,
            "max_frames_limit": max_frames,
        },
    )
    save_json_atomic(proto_path, protocol_rec)

    if max_frames is None and not failed_df.empty:
        raise RuntimeError(
            f"[{model_name}] Completed scoring with {len(failed_df)} failed test frames; "
            f"inspect {fail_path} before proceeding."
        )

    return {
        "scores_df": scores_df,
        "coverage_df": coverage_df,
        "failed_df": failed_df,
        "protocol": protocol_rec,
        "artifact_dir": artifact_dir,
    }
