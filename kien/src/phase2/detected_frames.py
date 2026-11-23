"""Export every PaDiM-positive canonical ROI frame, grouped by source video."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from ..phase1.adapter import read_image, write_image
from .visualization import draw_candidates
from .dataset import SampleLoader


def export_padim_detected_frames(run_dir: Path) -> dict:
    """Save annotated ROI PNGs from the saved Phase 2 evaluation results.

    A positive frame is defined by ``padim_pred == 1`` in frame_scores.csv.
    Candidate boxes come from the PaDiM records in candidates.jsonl.
    This export reuses saved predictions and does not run inference again.
    """
    run_dir = Path(run_dir).resolve()
    dataset_dir = run_dir / "dataset"
    reports_dir = run_dir / "reports"
    output_dir = run_dir / "padim_detected_frames"

    with (reports_dir / "frame_scores.csv").open(encoding="utf-8-sig", newline="") as f:
        positive_rows = [row for row in csv.DictReader(f) if row["padim_pred"] == "1"]
    positive_ids = {row["sample_id"] for row in positive_rows}

    manifest = {}
    with (dataset_dir / "manifest.jsonl").open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["sample_id"] in positive_ids:
                manifest[record["sample_id"]] = record

    candidates = defaultdict(list)
    with (reports_dir / "candidates.jsonl").open(encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            if record["model"] == "PaDiM" and record["sample_id"] in positive_ids:
                candidates[record["sample_id"]].append(record)

    output_dir.mkdir(parents=True, exist_ok=True)
    meta_path = run_dir/'run_metadata.json'
    metadata = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {}
    loader = SampleLoader(dataset_dir, metadata.get('model_input_sizes', {}).get('padim'))
    index_rows = []
    for score_row in positive_rows:
        sample_id = score_row["sample_id"]
        if sample_id not in manifest:
            raise ValueError(f"Positive frame missing from manifest: {sample_id}")
        record = manifest[sample_id]
        roi, _ = loader.pair(record)
        boxes = candidates[sample_id]
        annotated = draw_candidates(roi, boxes, color=(255, 255, 0))

        # Put metadata above the ROI so it does not cover candidate pixels.
        header = cv2.copyMakeBorder(annotated, 52, 0, 0, 0, cv2.BORDER_CONSTANT, value=(24, 24, 24))
        cv2.putText(header, f"PaDiM detected | frame {int(score_row['frame_idx'])}",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(header, f"score {float(score_row['padim_score']):.2f} | boxes {len(boxes)}",
                    (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (255, 255, 255), 1, cv2.LINE_AA)

        video_stem = Path(record["video_relpath"]).stem
        video_dir = output_dir / record["category"] / f"{video_stem}_{record['video_id']}"
        image_path = video_dir / f"frame_{int(record['frame_idx']):06d}_bottle_{int(record['bottle_id']):04d}.png"
        write_image(image_path, header)
        index_rows.append({
            "sample_id": sample_id,
            "video_id": record["video_id"],
            "video_relpath": record["video_relpath"],
            "category": record["category"],
            "split": record["split"],
            "frame_idx": record["frame_idx"],
            "bottle_id": record["bottle_id"],
            "timestamp_ms": record["timestamp_ms"],
            "padim_score": score_row["padim_score"],
            "candidate_count": len(boxes),
            "roi_path": record.get("roi_path", record.get("roi_metadata_path")),
            "saved_image": image_path.relative_to(run_dir).as_posix(),
        })

    with (output_dir / "index.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "sample_id", "video_id", "video_relpath", "category", "split",
            "frame_idx", "bottle_id", "timestamp_ms", "padim_score",
            "candidate_count", "roi_path", "saved_image",
        ])
        writer.writeheader()
        writer.writerows(index_rows)

    summary = {
        "positive_frames": len(index_rows),
        "videos": len({row["video_id"] for row in index_rows}),
        "frames_by_category": dict(Counter(row["category"] for row in index_rows)),
        "frames_by_split": dict(Counter(row["split"] for row in index_rows)),
        "frames_without_candidate_boxes": sum(row["candidate_count"] == 0 for row in index_rows),
        "output_dir": str(output_dir),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary
