"""
Exports and verifies the existing Phase 2/Phase 3 PaDiM artifact into the
unified model benchmark contract (`scripts.models.padim.export_existing`).

Does NOT re-fit or modify any existing Phase 2 or Phase 3 file.
Proves parity between `PaDiMBenchmarkAdapter` and the locked `frame_scores.csv`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd

from src.benchmark.calibration import calibrate_model_on_val_normal
from src.benchmark.data import (
    build_test_evaluation_plan,
    find_project_dir,
    get_model_artifact_dir,
    get_phase2_run_dir,
    iter_video_reconstructed_rois,
    load_benchmark_config,
    load_phase2_config,
    load_phase2_dataset_bundle,
)
from src.benchmark.protocol import (
    REQUIRED_COVERAGE_COLUMNS,
    REQUIRED_FAILURE_COLUMNS,
    REQUIRED_SCORE_COLUMNS,
    build_protocol_record,
    collect_environment_info,
    compute_annotations_digest,
    save_json_atomic,
    validate_scores_dataframe,
    verify_model_artifact_directory,
    verify_provenance_hashes,
)
from src.benchmark.scoring import score_anomaly_map
from src.models.padim.adapter import PaDiMBenchmarkAdapter
from src.phase2.provenance import compute_sha256_file


def export_existing_padim(
    project_dir: Optional[Path] = None,
    config_relpath: str = "configs/frame_anomaly_models.yaml",
    study_id: Optional[str] = None,
    verify_sample_frames: int = 5,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Verifies existing Phase 2 + Phase 3 PaDiM artifacts and writes the standardized
    reference bundle under `output/model_benchmark/<study_id>/padim/<model_run_id>/`.
    """
    project = find_project_dir(project_dir)
    cfg_bench = load_benchmark_config(project, config_relpath)
    cfg2 = load_phase2_config(project, cfg_bench)

    sid = str(study_id or cfg_bench.get("study_id", "pilot_phase2_run_02"))
    study_status = str(cfg_bench.get("study_status", "pilot"))
    phase2_run_id = str(cfg_bench.get("phase2_run_id", cfg2.get("run_id", "phase2_run_02")))
    padim_cfg = cfg_bench["models"]["padim"]
    model_name = str(padim_cfg.get("model_name", "PaDiM"))
    model_run_id = str(padim_cfg.get("model_run_id", f"padim_{phase2_run_id}"))

    run_dir = get_phase2_run_dir(project, cfg_bench, phase2_run_id)
    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    provenance_hashes = bundle["provenance_hashes"]

    ckpt_path = run_dir / "artifacts" / "padim_stats.pt"
    thresholds_path = run_dir / "artifacts" / "thresholds.json"
    p3_base = Path(cfg_bench.get("paths", {}).get("phase3_output_base_dir", "output/phase3_frame_benchmark"))
    if not p3_base.is_absolute():
        p3_base = project / p3_base
    p3_dir = p3_base / phase2_run_id

    p3_scores_path = p3_dir / "frame_scores.csv"
    p3_cov_path = p3_dir / "coverage_by_video.csv"
    p3_fail_path = p3_dir / "failed_frames.csv"
    p3_summary_path = p3_dir / "summary.json"

    for req in (ckpt_path, thresholds_path, p3_scores_path, p3_cov_path, p3_fail_path):
        if not req.is_file():
            raise FileNotFoundError(f"Missing required Phase 2/3 file for PaDiM export: {req}")

    p3_summary = json.loads(p3_summary_path.read_text(encoding="utf-8")) if p3_summary_path.is_file() else {}
    p3_device = str(p3_summary.get("padim_feature_device", padim_cfg.get("device", "cpu")))

    # 1. Load adapter on the exact device used by Phase 3 and verify checkpoint provenance
    adapter = PaDiMBenchmarkAdapter(device=p3_device, img_size=tuple(padim_cfg.get("img_size", [512, 256])))
    ckpt_meta = adapter.load(
        ckpt_path,
        expected_hashes=provenance_hashes,
        expected_img_size=tuple(padim_cfg.get("img_size", [512, 256])),
    )

    # 2. Load locked Phase 2 threshold and verify provenance
    thresholds_doc = json.loads(thresholds_path.read_text(encoding="utf-8"))
    if thresholds_doc.get("run_id") != phase2_run_id:
        raise ValueError(f"thresholds.json run_id mismatch: {thresholds_doc.get('run_id')} != {phase2_run_id}")
    padim_cal_raw = dict(thresholds_doc["PaDiM"])
    phase2_pooled_threshold = float(padim_cal_raw["frame_threshold"])
    primary_pooling = str(thresholds_doc.get("primary_pooling", "max"))

    cal_cfg = cfg_bench.get("calibration", {})
    quantile_agg = str(cal_cfg.get("quantile_aggregation", "video_mean"))
    frame_quantile = float(cal_cfg.get("frame_quantile", 0.99))

    artifact_dir = get_model_artifact_dir(project, cfg_bench, "padim", study_id=sid, model_run_id=model_run_id)
    ckpt_dir = artifact_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cal_out_path = artifact_dir / "calibration.json"

    # Compute uniform calibration on val_calibration using the exact same quantile_aggregation as all other models
    calibration_doc = calibrate_model_on_val_normal(
        detector=adapter,
        model_name=model_name,
        model_run_id=model_run_id,
        study_id=sid,
        run_dir=run_dir,
        checkpoint_sha256=str(adapter.checkpoint_sha256),
        output_calibration_path=None,
        frame_quantile=frame_quantile,
        primary_pooling=primary_pooling,
        quantile_aggregation=quantile_agg,
        top_k=int(cal_cfg.get("top_k", 50)),
        top_pct=float(cal_cfg.get("top_pct", 0.01)),
        expected_img_size=tuple(padim_cfg.get("img_size", [512, 256])),
        cfg2=cfg2,
    )
    calibration_doc["phase2_locked_pooled_threshold"] = phase2_pooled_threshold
    save_json_atomic(cal_out_path, calibration_doc)
    locked_threshold = float(calibration_doc["frame_threshold"])

    # 3. Extract PaDiM rows from Phase 3 frame_scores.csv without modifying source
    p3_scores_all = pd.read_csv(p3_scores_path)
    padim_scores = p3_scores_all[p3_scores_all["model"] == "PaDiM"].copy()
    if padim_scores.empty:
        raise ValueError(f"No PaDiM rows found in {p3_scores_path}")

    # Apply the uniform val_calibration threshold (`video_mean_q99`) while preserving identical continuous scores
    padim_scores["threshold"] = locked_threshold
    padim_scores["pred"] = (padim_scores["score"].to_numpy(dtype=float) >= locked_threshold).astype(int)

    # Reorder columns to exact contract order
    padim_scores = padim_scores[list(REQUIRED_SCORE_COLUMNS)].sort_values(
        ["model", "video", "frame_idx"]
    ).reset_index(drop=True)
    validate_scores_dataframe(padim_scores, expected_model="PaDiM", expected_threshold=locked_threshold)

    p3_cov = pd.read_csv(p3_cov_path)[list(REQUIRED_COVERAGE_COLUMNS)]
    p3_fail = pd.read_csv(p3_fail_path)[list(REQUIRED_FAILURE_COLUMNS)]
    p3_summary = json.loads(p3_summary_path.read_text(encoding="utf-8")) if p3_summary_path.is_file() else {}

    # 4. Live parity verification on sample test frames through PaDiMBenchmarkAdapter
    max_parity_diff = 0.0
    checked_frames = 0
    if verify_sample_frames > 0:
        eval_plan = build_test_evaluation_plan(project, run_dir, cfg2)
        score_lookup = {
            (str(r.video), int(r.frame_idx)): float(r.score)
            for _, r in padim_scores.iterrows()
        }
        for _, doc, _ in eval_plan["plan"]:
            for idx, ann, roi, mask, err in iter_video_reconstructed_rois(
                doc,
                expected_img_size=tuple(padim_cfg.get("img_size", [512, 256])),
            ):
                if err is not None or roi is None or mask is None:
                    raise RuntimeError(f"Parity check failed to reconstruct ROI for {doc['rel']}#{idx}: {err}")
                pred_out = adapter.predict(roi, mask)
                scored = score_anomaly_map(
                    pred_out["anomaly_map"],
                    pred_out["inspectable_mask"],
                    threshold=locked_threshold,
                    primary_pooling=primary_pooling,
                    model_name="PaDiM",
                )
                ref_score = score_lookup[(doc["rel"], int(idx))]
                diff = abs(float(scored["score"]) - ref_score)
                max_parity_diff = max(max_parity_diff, diff)
                if diff > 1e-4:
                    raise ValueError(
                        f"PaDiM adapter parity mismatch on {doc['rel']} frame {idx}: "
                        f"adapter={scored['score']} vs phase3={ref_score} (diff={diff})"
                    )
                checked_frames += 1
                if checked_frames >= verify_sample_frames:
                    break
            if checked_frames >= verify_sample_frames:
                break

    # 5. Write standardized artifact bundle
    checkpoint_meta_doc = {
        "schema_version": ckpt_meta.get("schema_version", "2.0"),
        "model_name": model_name,
        "model_run_id": model_run_id,
        "study_id": sid,
        "source_checkpoint_path": str(ckpt_path),
        "source_checkpoint_sha256": adapter.checkpoint_sha256,
        "backbone": ckpt_meta.get("backbone", "resnet18"),
        "pretrained_weights": ckpt_meta.get("weight_identifier", "torchvision.models.ResNet18_Weights.DEFAULT"),
        "layers": ["layer1", "layer2", "layer3"],
        "d_dim": ckpt_meta.get("d_dim", 100),
        "img_size": ckpt_meta.get("img_size", [512, 256]),
        "fill_rule": ckpt_meta.get("fill_rule", "zero"),
        "patch_grid": ckpt_meta.get("patch_grid", [128, 64]),
        "train_samples_count": ckpt_meta.get("num_samples", 439),
        "supported_patches": ckpt_meta.get("supported_patches"),
        "total_patches": ckpt_meta.get("total_patches"),
        "support_ratio": ckpt_meta.get("support_ratio"),
        "random_seed": ckpt_meta.get("random_seed", 1024),
        "internal_normalization_note": "per-patch sample mean and regularized covariance on 439 train_normal ROIs",
        "parity_check_frames": checked_frames,
        "parity_max_abs_diff": max_parity_diff,
        "provenance_hashes": dict(provenance_hashes),
    }
    save_json_atomic(ckpt_dir / "checkpoint_meta.json", checkpoint_meta_doc)

    scores_out_path = artifact_dir / "test_frame_scores.csv"
    cov_out_path = artifact_dir / "coverage_by_video.csv"
    fail_out_path = artifact_dir / "failed_frames.csv"
    proto_out_path = artifact_dir / "protocol.json"

    padim_scores.to_csv(scores_out_path, index=False, encoding="utf-8-sig")
    p3_cov.to_csv(cov_out_path, index=False, encoding="utf-8-sig")
    p3_fail.to_csv(fail_out_path, index=False, encoding="utf-8-sig")

    annotations_dir = project / cfg_bench.get("paths", {}).get("annotations_dir", "annotations")
    annotation_digest = compute_annotations_digest(annotations_dir)

    protocol_rec = build_protocol_record(
        study_id=sid,
        study_status=study_status,
        model_name=model_name,
        model_run_id=model_run_id,
        phase2_run_id=phase2_run_id,
        provenance_hashes=provenance_hashes,
        annotation_digest=annotation_digest,
        model_config=padim_cfg,
        checkpoint_sha256=str(adapter.checkpoint_sha256),
        calibration_sha256=compute_sha256_file(cal_out_path),
        scores_sha256=compute_sha256_file(scores_out_path),
        device=str(p3_summary.get("padim_feature_device", "cpu")),
        dtype="float32",
        input_size=padim_cfg.get("img_size", [512, 256]),
        fill_rule=str(padim_cfg.get("fill_rule", "zero")),
        primary_pooling=primary_pooling,
        frame_quantile=float(calibration_doc.get("target_frame_quantile", 0.99)),
        threshold=locked_threshold,
        threshold_source=f"val_calibration ({quantile_agg} q={frame_quantile})",
        n_test_videos=int((p3_cov["included"] == True).sum()),
        n_test_frames=int(len(padim_scores)),
        n_failed_frames=int(len(p3_fail)),
        runtime_seconds=0.0,
        extra_metadata={
            "exported_from_phase3_scores": str(p3_scores_path),
            "exported_from_phase3_sha256": compute_sha256_file(p3_scores_path),
            "parity_check_frames": checked_frames,
            "parity_max_abs_diff": max_parity_diff,
            "mean_latency_ms": float(padim_scores["latency_ms"].mean()),
            "median_latency_ms": float(padim_scores["latency_ms"].median()),
        },
    )
    save_json_atomic(proto_out_path, protocol_rec)

    # Save benchmark environment lockfile at study root
    env_lock_path = artifact_dir.parent.parent / "environment.json"
    save_json_atomic(env_lock_path, collect_environment_info())

    verified = verify_model_artifact_directory(
        artifact_dir=artifact_dir,
        expected_model="PaDiM",
        expected_provenance_hashes=provenance_hashes,
        require_zero_failed_frames=True,
    )

    if verbose:
        print("==================================================")
        print("Exported & Verified Existing PaDiM Benchmark Reference")
        print(f"Artifact Directory: {artifact_dir}")
        print(f"Locked Threshold:   {locked_threshold:.6f} (val_calibration, q=0.99)")
        print(f"Paired Test Frames: {len(padim_scores)} across {(p3_cov['included'] == True).sum()} videos")
        print(f"Parity Check:       {checked_frames} frames checked, max_abs_diff={max_parity_diff:.2e}")
        print(f"Environment Lock:   {env_lock_path}")
        print("==================================================")

    return verified


def main() -> None:
    ap = argparse.ArgumentParser(description="Export and verify existing Phase 2/3 PaDiM artifacts into benchmark contract")
    ap.add_argument("--project", type=Path, default=None)
    ap.add_argument("--config", type=str, default="configs/frame_anomaly_models.yaml")
    ap.add_argument("--study-id", type=str, default=None)
    ap.add_argument("--verify-frames", type=int, default=5)
    args = ap.parse_args()

    export_existing_padim(
        project_dir=args.project,
        config_relpath=args.config,
        study_id=args.study_id,
        verify_sample_frames=args.verify_frames,
        verbose=True,
    )


if __name__ == "__main__":
    main()
