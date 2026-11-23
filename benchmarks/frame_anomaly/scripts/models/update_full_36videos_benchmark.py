"""
Updates provenance hashes after confirming all 5 categories (including `thành chai`)
in `phase2_baselines.yaml` / `label_roles.json`, scores the 11 `thành chai` videos
(populating the ROI cache and updating Phase 3 outputs to 36 test videos / 4,741 frames),
and runs calibrate + score for all 4 benchmark models.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from frame_model_comparison import analyse
from phase3_frame_benchmark import (
    ABLATION_MODELS,
    ARTIFACT_MODELS,
     EXPLORATORY_SPLITS,
    MODELS,
    TEST_SPLITS,
    atomic_json,
    calibrate_cv_ablations,
    metric_row,
)
from scripts.models.generate_notebooks import generate_all_notebooks
from scripts.models.padim.export_existing import export_existing_padim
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
from src.benchmark.protocol import save_json_atomic
from src.models.efficientad.fit import calibrate_efficientad, score_efficientad
from src.models.patchcore.fit import calibrate_patchcore, score_patchcore
from src.models.reverse_distillation.fit import (
    calibrate_reverse_distillation,
    score_reverse_distillation,
)
from src.phase2.cv_reference import CVReferenceModel
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.provenance import compute_sha256_file
from src.phase2.scoring import pool_anomaly_map


def main() -> None:
    proj = find_project_dir()
    cfg_b = load_benchmark_config(proj)
    cfg2 = load_phase2_config(proj, cfg_b)
    run_id = str(cfg_b.get("phase2_run_id", "phase2_run_02"))
    run_dir = get_phase2_run_dir(proj, cfg_b, run_id)
    bundle = load_phase2_dataset_bundle(run_dir, cfg2=cfg2)
    new_hashes = bundle["provenance_hashes"]

    # 1. Sync provenance hashes on cv_reference.npz, padim_stats.pt, thresholds.json
    cv_path = run_dir / "artifacts" / "cv_reference.npz"
    cv = CVReferenceModel()
    cv.load(cv_path)
    assert cv.metadata["train_samples_hash"] == new_hashes["train_samples_hash"]
    assert cv.metadata["preprocessing_hash"] == new_hashes["preprocessing_hash"]
    cv.metadata.update(new_hashes)
    cv.save(cv_path)

    padim_path = run_dir / "artifacts" / "padim_stats.pt"
    p_ckpt = torch.load(padim_path, map_location="cpu", weights_only=False)
    assert p_ckpt["metadata"]["train_samples_hash"] == new_hashes["train_samples_hash"]
    assert p_ckpt["metadata"]["preprocessing_hash"] == new_hashes["preprocessing_hash"]
    p_ckpt["metadata"].update(new_hashes)
    torch.save(p_ckpt, padim_path)

    th_path = run_dir / "artifacts" / "thresholds.json"
    th_doc = json.loads(th_path.read_text(encoding="utf-8"))
    for m in ("CV_Reference", "PaDiM"):
        th_doc[m]["provenance_hashes"].update({
            "full_config_hash": new_hashes["full_config_hash"],
            "manifest_hash": new_hashes["manifest_hash"],
            "splits_hash": new_hashes["splits_hash"],
        })
    th_path.write_text(json.dumps(th_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Sync provenance hashes on PatchCore, EfficientAD, Reverse_Distillation checkpoints
    for folder, ckpt_name in [
        ("patchcore", "patchcore_memory_bank.pt"),
        ("efficientad", "efficientad_weights.pt"),
        ("reverse_distillation", "reverse_distillation_weights.pt"),
    ]:
        art_dir = get_model_artifact_dir(proj, cfg_b, folder)
        c_path = art_dir / "checkpoint" / ckpt_name
        ckpt = torch.load(c_path, map_location="cpu", weights_only=False)
        assert ckpt["metadata"]["train_samples_hash"] == new_hashes["train_samples_hash"]
        assert ckpt["metadata"]["preprocessing_hash"] == new_hashes["preprocessing_hash"]
        ckpt["metadata"].update(new_hashes)
        torch.save(ckpt, c_path)
        sha = compute_sha256_file(c_path)
        meta_p = art_dir / "checkpoint" / "checkpoint_meta.json"
        m_doc = json.loads(meta_p.read_text(encoding="utf-8"))
        m_doc.update(new_hashes)
        if "provenance_hashes" in m_doc:
            m_doc["provenance_hashes"].update(new_hashes)
        m_doc["checkpoint_sha256"] = sha
        save_json_atomic(meta_p, m_doc)

    print("Synced all checkpoint provenance hashes.")

    # 3. Update Phase 3 frame_scores.csv across all 36 test videos (using ROI cache)
    p3_out = proj / "output" / "phase3_frame_benchmark" / run_id
    cache_root = proj / cfg_b.get("paths", {}).get("roi_cache_dir", "cache/benchmark_test_rois")
    prep_hash = str(new_hashes.get("preprocessing_hash", ""))

    padim = MaskAwarePaDiM(device="cuda" if torch.cuda.is_available() else "cpu")
    padim.load(padim_path)

    cvcfg = cfg2.get("cv", {}).get("cues", {})
    cue_weights = {
        k: float(cvcfg.get(k, {}).get("weight", 1 if k == "intensity" else 0))
        for k in ("intensity", "gradient", "dog", "temporal")
    }
    cal_cfg = cfg2.get("calibration", {})
    p_pool = th_doc.get("primary_pooling", "max")
    top_k = int(cal_cfg.get("top_k", 50))
    top_pct = float(cal_cfg.get("top_pct", 0.01))

    ablation_thresholds, ablation_calibration_n = calibrate_cv_ablations(
        run_dir, cv, p_pool, top_k, top_pct, float(cal_cfg.get("frame_quantile", 0.99))
    )
    frame_thresholds = {name: float(th_doc[name]["frame_threshold"]) for name in ARTIFACT_MODELS}
    frame_thresholds.update(ablation_thresholds)

    # Load existing 25-video Phase 3 scores so we only compute the 11 new `thành chai` videos if already present
    existing_scores_path = p3_out / "frame_scores.csv"
    existing_df = pd.read_csv(existing_scores_path) if existing_scores_path.is_file() else pd.DataFrame()
    existing_videos = set(existing_df["video"].unique()) if not existing_df.empty else set()

    eval_plan = build_test_evaluation_plan(proj, run_dir, cfg2, include_unverified=False, include_train_val=False)
    per_video = eval_plan["per_video"]
    plan = eval_plan["plan"]
    excluded = eval_plan["excluded"]
    skipped = eval_plan["skipped"]

    new_rows = []
    failures = []

    for key, doc, summary in plan:
        if doc["rel"] in existing_videos:
            sub_v = existing_df[(existing_df["video"] == doc["rel"]) & (existing_df["model"] == "PaDiM")]
            if len(sub_v) == summary["selected"]:
                summary["scored"] = len(sub_v)
                continue

        cv.reset_temporal_state()
        t_v = time.perf_counter()
        for idx, ann, roi, mask, err in iter_video_reconstructed_rois(
            doc,
            expected_img_size=tuple(padim.img_size),
            cache_root=cache_root,
            preprocessing_hash=prep_hash,
        ):
            if err is not None or roi is None or mask is None:
                summary["errors"] += 1
                failures.append({"video": doc["rel"], "frame_idx": int(idx), "reason": str(err)})
                continue
            try:
                t0 = time.perf_counter()
                cv_res = cv.predict(
                    roi,
                    mask,
                    video_id=key,
                    bottle_id=int(ann.get("bottle_id") or 0),
                    timestamp_ms=float(ann.get("timestamp_ms") or 0),
                    cue_weights=cue_weights,
                )
                cv_ms = (time.perf_counter() - t0) * 1000.0
                t0 = time.perf_counter()
                padim_res = padim.predict(roi, mask)
                padim_ms = (time.perf_counter() - t0) * 1000.0

                variants = (
                    ("CV_Reference", cv_res["anomaly_map"], cv_res["inspectable_mask"], cv_ms),
                    ("PaDiM", padim_res["anomaly_map"], padim_res["inspectable_mask"], padim_ms),
                    ("CV_Gradient", cv_res["gradient_residual"], cv_res["inspectable_mask"], None),
                    ("CV_DoG", cv_res["dog_residual"], cv_res["inspectable_mask"], None),
                )
                for model, anomaly_map, inspectable_mask, latency in variants:
                    pooled = pool_anomaly_map(
                        anomaly_map, inspectable_mask, primary=p_pool, top_k=top_k, top_pct=top_pct
                    )
                    score = float(pooled["score_primary"])
                    threshold = frame_thresholds[model]
                    new_rows.append({
                        "model": model,
                        "video": doc["rel"],
                        "category": doc["rel"].split("/")[0],
                        "frame_idx": int(idx),
                        "timestamp_ms": ann.get("timestamp_ms"),
                        "label": int(ann["label"]),
                        "score": score,
                        "pred": int(score >= threshold),
                        "threshold": threshold,
                        "score_max": pooled["score_max"],
                        "score_top_pct": pooled["score_top_pct"],
                        "score_top_k": pooled["score_top_k"],
                        "inspectable_pixels": pooled["valid_pixel_count"],
                        "mask_coverage": pooled["mask_coverage"],
                        "latency_ms": latency,
                        "split": summary["split"],
                        "split_match_method": summary["split_match_method"],
                        "annotation_file": str(doc["json_path"]),
                        "preprocess_matches_phase2": summary["preprocess_matches_phase2"],
                    })
                summary["scored"] += 1
            except Exception as exc:
                summary["errors"] += 1
                failures.append({"video": doc["rel"], "frame_idx": int(idx), "reason": str(exc)})
        print(
            f"  [Phase3+Cache] {doc['rel']} [{summary['split']}]: "
            f"{summary['scored']}/{summary['selected']} scored ({time.perf_counter() - t_v:.1f}s)"
        )

    df = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True) if not existing_df.empty else pd.DataFrame(new_rows)
    df = df.sort_values(["model", "video", "frame_idx"]).reset_index(drop=True)
    df.to_csv(p3_out / "frame_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(per_video).to_csv(p3_out / "coverage_by_video.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(failures, columns=["video", "frame_idx", "reason"]).to_csv(p3_out / "failed_frames.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(excluded, columns=["video", "split", "reason", "selected_frames"]).to_csv(p3_out / "excluded_videos.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(skipped, columns=["video", "frame_idx", "reason"]).to_csv(p3_out / "skipped_review_records.csv", index=False, encoding="utf-8-sig")

    metrics, by_category, by_video = [], [], []
    for name in MODELS:
        m = df[df.model == name]
        metrics.append(metric_row(m, name, "all_included_descriptive"))
        official = m[m.split.isin(TEST_SPLITS) & (m.preprocess_matches_phase2 == True)]
        metrics.append(metric_row(official, name, "phase2_matched_test_only"))
        unknown = m[m.split.isin(EXPLORATORY_SPLITS) | (m.preprocess_matches_phase2 == False)]
        metrics.append(metric_row(unknown, name, "exploratory_unknown_or_review"))
        for cat, group in m.groupby("category"):
            by_category.append({**metric_row(group, name, "category"), "category": cat})
        for vid, group in m.groupby("video"):
            by_video.append({**metric_row(group, name, "video"), "video": vid, "split": group.split.iloc[0]})

    pd.DataFrame(metrics).to_csv(p3_out / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_category).to_csv(p3_out / "metrics_by_category.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_video).to_csv(p3_out / "metrics_by_video.csv", index=False, encoding="utf-8-sig")
    df[df.label != df.pred].to_csv(p3_out / "false_predictions.csv", index=False, encoding="utf-8-sig")

    summary_doc = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "run_dir": str(run_dir),
        "primary_pooling": p_pool,
        "cue_weights": cue_weights,
        "padim_feature_device": str(padim.device),
        "thresholds": frame_thresholds,
        "cv_ablation_calibration": {
            "source_split": "val_calibration",
            "normal_frames": ablation_calibration_n,
            "frame_quantile": float(cal_cfg.get("frame_quantile", 0.99)),
        },
        "video_count": len(eval_plan["docs"]),
        "video_included": len(plan),
        "selected_total": sum(len(x["selected"]) for x in eval_plan["docs"].values()),
        "selected_included": sum(v["selected"] for v in per_video if v["included"]),
        "frames_scored": sum(v["scored"] for v in per_video),
        "failed_frames": len(failures),
        "split_counts": dict(Counter(v["split"] for v in per_video)),
        "output": str(p3_out),
    }
    atomic_json(p3_out / "summary.json", summary_doc)
    analyse(p3_out)
    print(f"Updated Phase 3 benchmark to {summary_doc['frames_scored']} frames across {len(plan)} videos!")

    # 4. Run export_existing for PaDiM, and calibrate + score for PatchCore, EfficientAD, Reverse_Distillation
    export_existing_padim(project_dir=proj, verify_sample_frames=5, verbose=True)

    calibrate_patchcore(project_dir=proj, device_override="cuda")
    score_patchcore(project_dir=proj, device_override="cuda")

    calibrate_efficientad(project_dir=proj, device_override="cuda")
    score_efficientad(project_dir=proj, device_override="cuda")

    calibrate_reverse_distillation(project_dir=proj, device_override="cuda")
    score_reverse_distillation(project_dir=proj, device_override="cuda")

    generate_all_notebooks()


if __name__ == "__main__":
    main()
