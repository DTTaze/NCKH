"""
Phase 2 Manifest Contract and Split Utilities.

Implements Milestone B & P0/P1 requirements:
- Manifest JSONL schema validation
- Complete record validation (full dataset, not just sample)
- Rejection recording to dataset_rejections.jsonl
- Group-disjoint dataset splitting (train_normal, val_calibration, test_normal, test_anomaly, unlabeled_review)
- Matching with (video_id, bottle_id, frame_idx) and duplicate stem detection
- Subsampling for training (100ms interval, max 40 frames/video)
- Strict role checking preventing test records in train/val
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from ..phase1.adapter import read_image, read_mask


def metadata_records(metadata_dir: Path, base_dir: Path, cfg_hash: str) -> List[Dict[str, Any]]:
    from ..phase1.roi import SCHEMA, file_hash
    records = []
    for path in sorted(Path(metadata_dir).glob('*_frames.jsonl')):
        digest = file_hash(path)
        for line in path.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get('schema_version') != SCHEMA:
                raise ValueError(f'Legacy geometry in {path}; re-export Phase 1 into a new run')
            if row['preprocessing_hash'] != cfg_hash:
                raise ValueError(f'Preprocessing mismatch: {path}')
            if not row['quality_ok']:
                continue
            vid, bid, idx = row['video_id'], row['bottle_id'], row['frame_idx']
            records.append(dict(sample_id=f'{vid}_b{bid:04d}_f{idx:06d}', video_id=vid,
                group_id=vid, video_relpath=row['video'], bottle_id=bid, frame_idx=idx,
                timestamp_ms=row['timestamp_ms'], category=row['category'], label='unknown',
                label_status='pending', split='unlabeled_review', quality_ok=True,
                preprocessing_hash=cfg_hash, source_fps=row['source_fps'],
                source_sha256=row['source_sha256'], roi_schema_version=SCHEMA,
                roi_metadata_path=path.resolve().relative_to(Path(base_dir).resolve()).as_posix(),
                roi_metadata_sha256=digest))
    ids = [r['sample_id'] for r in records]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate metadata sample identity')
    # Identical content copied under different names must not become independent videos.
    identities = {}
    for record in records:
        previous = identities.setdefault(record['source_sha256'], record['video_id'])
        if previous != record['video_id']:
            raise ValueError('Duplicate source video content under different video IDs')
    return records


@dataclass
class FrameManifestRecord:
    sample_id: str
    video_id: str
    video_relpath: str
    bottle_id: int
    group_id: str
    category: str
    label: str               # "normal", "anomaly", "unknown"
    label_status: str        # "confirmed", "pending"
    split: str               # "train_normal", "val_calibration", "test_normal", "test_anomaly", "unlabeled_review"
    frame_idx: int
    timestamp_ms: float
    quality_ok: bool
    preprocessing_hash: str
    source_fps: float
    roi_path: Optional[str] = None
    valid_mask_path: Optional[str] = None
    weight_path: Optional[str] = None
    roi_metadata_path: Optional[str] = None
    roi_metadata_sha256: Optional[str] = None
    roi_schema_version: Optional[str] = None
    source_sha256: Optional[str] = None
    canonical_bottle_path: Optional[str] = None
    canonical_bottle_mask_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FrameManifestRecord:
        return cls(**data)


def validate_sample_contract(record: Dict[str, Any], base_dir: Path) -> Tuple[bool, List[str]]:
    """
    Validates Milestone B1 data contract for a single record:
    - roi_path exists, BGR uint8, 3 channels
    - valid_mask exists, binary uint8 (0 or 255), matches roi (H, W)
    - weight_path exists, float32 npz with key 'weight', finite in [0, 1]
    - weight outside valid_mask is exactly 0.0
    """
    base_dir = Path(base_dir)
    errors: List[str] = []

    if record.get('roi_metadata_path'):
        from .dataset import SampleLoader
        loader = SampleLoader(base_dir)
        try:
            sample = loader.load(record)
            if not record.get('quality_ok') or not np.any(sample['mask']):
                raise ValueError('Rejected or empty ROI')
            return True, []
        except Exception as exc:
            return False, [str(exc)]
        finally:
            loader.close()

    roi_file = base_dir / record.get("roi_path", "")
    mask_file = base_dir / record.get("valid_mask_path", "")
    weight_file = base_dir / record.get("weight_path", "")

    if not roi_file.is_file():
        errors.append(f"Missing roi_path file: {roi_file}")
        return False, errors
    if not mask_file.is_file():
        errors.append(f"Missing valid_mask_path file: {mask_file}")
        return False, errors
    if not weight_file.is_file():
        errors.append(f"Missing weight_path file: {weight_file}")
        return False, errors

    try:
        roi = read_image(roi_file)
        if roi.dtype != np.uint8 or roi.ndim != 3 or roi.shape[2] != 3:
            errors.append(f"Invalid ROI shape/dtype: shape={roi.shape}, dtype={roi.dtype}")
    except Exception as e:
        errors.append(f"Failed to read ROI image: {e}")
        return False, errors

    try:
        mask = read_mask(mask_file)
        if mask.dtype != np.uint8 or mask.ndim != 2:
            errors.append(f"Invalid mask shape/dtype: shape={mask.shape}, dtype={mask.dtype}")
        if mask.shape != roi.shape[:2]:
            errors.append(f"Mask shape {mask.shape} != ROI shape {roi.shape[:2]}")
        unique_vals = set(np.unique(mask))
        if not unique_vals.issubset({0, 255}):
            errors.append(f"Mask is not binary (expected {{0, 255}}, got {unique_vals})")
    except Exception as e:
        errors.append(f"Failed to read valid mask: {e}")
        return False, errors

    try:
        with np.load(str(weight_file)) as npz_data:
            if "weight" not in npz_data:
                errors.append(f"NPZ missing 'weight' key in {weight_file}")
            else:
                weight = npz_data["weight"]
                if weight.dtype != np.float32:
                    errors.append(f"Weight dtype is {weight.dtype}, expected float32")
                if weight.shape != roi.shape[:2]:
                    errors.append(f"Weight shape {weight.shape} != ROI shape {roi.shape[:2]}")
                if not np.all(np.isfinite(weight)):
                    errors.append("Weight contains NaN or Inf values")
                if np.any((weight < 0.0) | (weight > 1.0)):
                    errors.append("Weight values outside [0.0, 1.0]")
                # Strictly check weight outside valid mask is 0
                outside_mask = mask == 0
                if np.any(weight[outside_mask] != 0.0):
                    errors.append("Weight outside valid mask is non-zero")
    except Exception as e:
        errors.append(f"Failed to read weight file: {e}")
        return False, errors

    return len(errors) == 0, errors


def validate_all_records(
    records: List[Dict[str, Any]],
    base_dir: Path,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Validates ALL records in the manifest contract.
    Returns (valid_records, rejected_records).
    Each rejected record contains 'sample_id', 'record', and 'reasons'.
    """
    valid: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    from .dataset import SampleLoader
    loader = SampleLoader(base_dir)
    try:
        for r in records:
            if r.get('roi_metadata_path'):
                try:
                    sample = loader.load(r)
                    if not r.get('quality_ok') or not np.any(sample['mask']):
                        raise ValueError('Rejected or empty ROI')
                    ok, errs = True, []
                except Exception as exc:
                    ok, errs = False, [str(exc)]
            else:
                ok, errs = validate_sample_contract(r, base_dir)
            if ok:
                valid.append(r)
            else:
                rejected.append({'sample_id': r.get('sample_id', 'unknown'), 'reasons': errs, 'record': r})
    finally:
        loader.close()

    return valid, rejected


def save_rejections_jsonl(rejections: List[Dict[str, Any]], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for item in rejections:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def generate_splits(
    manifest_records: List[Dict[str, Any]],
    seed: int = 42,
    normal_train_count: int = 12,
    normal_val_count: int = 4,
    normal_test_count: int = 4,
    label_roles: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, List[str]], List[Dict[str, Any]]]:
    """
    Split dataset by video group ensuring strict disjointness across groups.
    20 normal videos: 12 train, 4 calibration, 4 test.
    Confirmed positive categories/videos -> test_anomaly.
    Pending categories/videos -> unlabeled_review.
    Supports label_roles by video_id or by category.
    """
    rng = random.Random(seed)

    # Collect unique videos per category and video metadata
    videos_by_cat: Dict[str, Set[str]] = {}
    video_to_cat: Dict[str, str] = {}
    video_to_group: Dict[str, str] = {}
    for r in manifest_records:
        cat = r["category"]
        vid = r["video_id"]
        grp = r.get("group_id", vid)
        videos_by_cat.setdefault(cat, set()).add(vid)
        video_to_cat[vid] = cat
        video_to_group[vid] = grp

    # Default role mapping by category if not provided
    default_cat_roles = {
        "bình thường": {"label": "normal", "status": "confirmed"},
        "nhỏ đỏ": {"label": "anomaly", "status": "confirmed"},
        "PET+nhiều dị vật": {"label": "anomaly", "status": "confirmed"},
        "vật thể đen": {"label": "anomaly", "status": "confirmed"},
        "thành chai": {"label": "anomaly", "status": "confirmed"},
    }
    user_roles = label_roles if label_roles is not None else default_cat_roles

    splits: Dict[str, List[str]] = {
        "train_normal": [],
        "val_calibration": [],
        "test_normal": [],
        "test_anomaly": [],
        "unlabeled_review": [],
    }

    # Resolve video role helper
    def get_role_for_video(vid: str, cat: str) -> Dict[str, str]:
        if vid in user_roles:
            r = dict(user_roles[vid])
        else:
            r = dict(user_roles.get(cat, {"label": "unknown", "status": "pending"}))
        status = r.get("status") or r.get("label_status", "pending")
        label = r.get("label", "unknown")
        return {"label": label, "status": status, "label_status": status}

    # Separate normal videos vs anomalous/pending
    all_normal_vids: List[str] = []
    anomaly_vids: List[str] = []
    pending_vids: List[str] = []

    unique_vids = sorted(list(video_to_cat.keys()))
    for vid in unique_vids:
        cat = video_to_cat[vid]
        role = get_role_for_video(vid, cat)
        if role["label"] == "normal" and role["status"] == "confirmed":
            all_normal_vids.append(vid)
        elif role["label"] == "anomaly" and role["status"] in ("confirmed", "pending_verification", "provisional"):
            anomaly_vids.append(vid)
        else:
            pending_vids.append(vid)

    rng.shuffle(all_normal_vids)

    n_total = len(all_normal_vids)
    if n_total < normal_train_count + normal_val_count + normal_test_count:
        n_tr = max(1, int(n_total * 0.6))
        n_val = max(1, int(n_total * 0.2))
        n_te = max(1, n_total - n_tr - n_val)
    else:
        n_tr = normal_train_count
        n_val = normal_val_count
        n_te = normal_test_count

    splits["train_normal"] = sorted(all_normal_vids[:n_tr])
    splits["val_calibration"] = sorted(all_normal_vids[n_tr : n_tr + n_val])
    splits["test_normal"] = sorted(all_normal_vids[n_tr + n_val : n_tr + n_val + n_te])
    splits["test_anomaly"] = sorted(anomaly_vids)
    splits["unlabeled_review"] = sorted(pending_vids)

    # Validate group disjointness across splits
    validate_group_disjointness(splits, manifest_records)

    # Create mapping from video_id to split name
    video_to_split: Dict[str, str] = {}
    for split_name, vids in splits.items():
        for vid in vids:
            video_to_split[vid] = split_name

    # Update manifest records with split and labels
    updated_records: List[Dict[str, Any]] = []
    for r in manifest_records:
        rec = dict(r)
        vid = rec["video_id"]
        cat = rec["category"]
        role = get_role_for_video(vid, cat)
        rec["label"] = role["label"]
        rec["label_status"] = role["status"]
        rec["split"] = video_to_split.get(vid, "unlabeled_review")
        updated_records.append(rec)

    return splits, updated_records


def validate_group_disjointness(
    splits: Dict[str, List[str]],
    manifest_records: List[Dict[str, Any]],
) -> None:
    """
    Verifies that group_id (or physical bottle / session / video_id)
    is strictly disjoint across all splits.
    Raises ValueError if any group appears in more than one split.
    """
    vid_to_grp = {r["video_id"]: r.get("group_id", r["video_id"]) for r in manifest_records}
    groups_by_split: Dict[str, Set[str]] = {}

    for s_name, vids in splits.items():
        grps = {vid_to_grp.get(v, v) for v in vids}
        groups_by_split[s_name] = grps

    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = groups_by_split[s1].intersection(groups_by_split[s2])
            if overlap:
                raise ValueError(
                    f"Group leakage detected! Group(s) {overlap} found in both '{s1}' and '{s2}'."
                )


def sample_train_records(
    records: List[Dict[str, Any]],
    min_time_delta_ms: float = 100.0,
    max_frames_per_video: int = 40,
) -> List[str]:
    """
    Subsamples training frames to reduce correlation:
    - ONLY from confirmed train_normal split!
    - minimum delta time between frames (100 ms)
    - maximum frames per video (40 frames)
    Returns selected sample_ids.
    """
    train_records = [
        r for r in records
        if r.get("split") == "train_normal"
        and r.get("label_status", "confirmed") == "confirmed"
        and r.get("label", "normal") == "normal"
    ]
    by_video: Dict[str, List[Dict[str, Any]]] = {}
    for r in train_records:
        by_video.setdefault(r["video_id"], []).append(r)

    selected_ids: List[str] = []
    for vid, v_recs in sorted(by_video.items()):
        sorted_recs = sorted(v_recs, key=lambda x: (x["bottle_id"], x["timestamp_ms"], x["frame_idx"]))
        video_selected: List[str] = []
        last_time: Optional[float] = None
        last_bottle: Optional[int] = None

        for r in sorted_recs:
            t = r["timestamp_ms"]
            b = r["bottle_id"]
            if (
                last_time is None
                or b != last_bottle
                or (t - last_time) >= min_time_delta_ms
            ):
                video_selected.append(r["sample_id"])
                last_time = t
                last_bottle = b
                if len(video_selected) >= max_frames_per_video:
                    break

        selected_ids.extend(video_selected)

    return selected_ids


def enforce_train_normal_only(records: List[Dict[str, Any]], context: str = "Fitting") -> None:
    """
    Strict safety check: ensures records provided for training contain
    ONLY confirmed normal train samples.
    Raises ValueError immediately if any test or abnormal record is found.
    """
    for r in records:
        if r.get("split") != "train_normal":
            raise ValueError(
                f"[{context}] Data leakage violation: record {r.get('sample_id')} has split '{r.get('split')}', "
                f"must strictly be 'train_normal'."
            )
        if r.get("label") != "normal":
            raise ValueError(
                f"[{context}] Data leakage violation: record {r.get('sample_id')} has label '{r.get('label')}', "
                f"must strictly be 'normal'."
            )
        if r.get("label_status") != "confirmed":
            raise ValueError(
                f"[{context}] Record {r.get('sample_id')} has unconfirmed label_status '{r.get('label_status')}'. "
                f"Training only permits confirmed normal records."
            )


def enforce_val_calibration_only(records: List[Dict[str, Any]], context: str = "Calibration") -> None:
    """
    Strict safety check: ensures records provided for calibration contain
    ONLY confirmed normal calibration samples.
    Raises ValueError immediately if any test or abnormal record is found.
    """
    for r in records:
        if r.get("split") != "val_calibration":
            raise ValueError(
                f"[{context}] Calibration leakage violation: record {r.get('sample_id')} has split '{r.get('split')}', "
                f"must strictly be 'val_calibration'."
            )
        if r.get("label") != "normal":
            raise ValueError(
                f"[{context}] Calibration leakage violation: record {r.get('sample_id')} has label '{r.get('label')}', "
                f"must strictly be 'normal'."
            )
        if r.get("label_status") != "confirmed":
            raise ValueError(
                f"[{context}] Calibration record {r.get('sample_id')} has unconfirmed status '{r.get('label_status')}'. "
                f"Calibration only permits confirmed normal records."
            )


def save_manifest_jsonl(records: List[Dict[str, Any]], output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.name}.tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import os
    os.replace(temp_path, output_path)


def load_manifest_jsonl(input_path: Path) -> List[Dict[str, Any]]:
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {input_path}")
    records = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
