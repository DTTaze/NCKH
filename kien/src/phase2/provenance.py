"""
Phase 2 Provenance and Fingerprint Utilities.

Implements strict artifact hashing, schema checking, and run metadata management.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Union


SCHEMA_VERSION = "2.0"
PRETRAINED_WEIGHT_IDENTIFIER = "torchvision.models.ResNet18_Weights.DEFAULT"


def compute_sha256_bytes(data: bytes) -> str:
    """Computes SHA-256 hash of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def compute_sha256_file(file_path: Union[str, Path]) -> str:
    """Computes SHA-256 hash of a file on disk."""
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot compute hash: file not found {file_path}")
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_dict_hash(d: Dict[str, Any]) -> str:
    """Computes SHA-256 hash of a JSON-serializable dictionary with canonical sorting."""
    serialized = json.dumps(d, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def get_code_revision(repo_dir: Optional[Path] = None) -> str:
    """Gets git commit SHA if available, else fallback to hash of src/phase2 code."""
    if repo_dir is None:
        repo_dir = Path(__file__).resolve().parent.parent.parent
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=3,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass

    # Fallback: compute hash of all .py files in src/phase2
    h = hashlib.sha256()
    phase2_src = Path(__file__).resolve().parent
    for py_file in sorted(phase2_src.glob("*.py")):
        if py_file.is_file():
            h.update(py_file.read_bytes())
    return f"local_files_{h.hexdigest()[:16]}"


def atomic_save(target_path: Union[str, Path], save_func: Callable[[Path], None]) -> None:
    """
    Saves a file atomically by writing to a temporary file with same extension first,
    then renaming to target_path using os.replace.
    """
    import gc
    import time

    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target_path.with_name(f"{target_path.stem}_tmp_{os.getpid()}{target_path.suffix}")
    try:
        save_func(temp_path)
        if not temp_path.exists():
            raise RuntimeError(f"Atomic save function did not produce temp file: {temp_path}")

        # On Windows, brief file lock by anti-virus or file writers can trigger PermissionError; retry briefly
        last_err = None
        for attempt in range(10):
            try:
                os.replace(temp_path, target_path)
                last_err = None
                break
            except PermissionError as e:
                last_err = e
                gc.collect()
                time.sleep(0.1)
        if last_err is not None:
            raise last_err
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass


def validate_run_inputs(run_dir: Path, cfg_dict: Dict[str, Any]) -> None:
    """Reject changed configs/manifests before training, calibration or evaluation."""
    run_dir = Path(run_dir)
    path = run_dir / 'run_metadata.json'
    if not path.is_file():
        if cfg_dict.get('dataset', {}).get('backend') == 'metadata':
            raise FileNotFoundError('Metadata runs require split-generated run_metadata.json')
        return
    meta = load_run_metadata(path)
    expected = {'full_config_hash': compute_dict_hash(cfg_dict),
                'manifest_hash': compute_sha256_file(run_dir/'dataset'/'manifest.jsonl'),
                'splits_hash': compute_sha256_file(run_dir/'dataset'/'splits.json')}
    sample_path = run_dir/'dataset'/'train_samples.json'
    if sample_path.is_file():
        selected = json.loads(sample_path.read_text(encoding='utf-8'))['selected_sample_ids']
        expected['train_samples_hash'] = compute_sha256_bytes(json.dumps(sorted(selected)).encode('utf-8')) if selected else None
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'{key} mismatch; use a new run and retrain/recalibrate')


def create_run_metadata(
    run_id: str,
    dataset_root: Path,
    cfg_dict: Dict[str, Any],
    preprocessing_hash: str,
    manifest_path: Optional[Path] = None,
    splits_path: Optional[Path] = None,
    label_roles: Optional[Dict[str, Any]] = None,
    train_samples: Optional[List[str]] = None,
    extra_notes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Generates run_metadata dictionary capturing complete experiment provenance.
    """
    full_config_hash = compute_dict_hash(cfg_dict)
    manifest_hash = compute_sha256_file(manifest_path) if manifest_path and manifest_path.is_file() else None
    splits_hash = compute_sha256_file(splits_path) if splits_path and splits_path.is_file() else None
    label_roles_hash = compute_dict_hash(label_roles) if label_roles else None
    train_samples_hash = compute_sha256_bytes(json.dumps(sorted(train_samples or [])).encode("utf-8")) if train_samples else None

    metadata = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "dataset_root": str(dataset_root),
        "roi_schema_version": 'source-roi-v1' if cfg_dict.get('dataset', {}).get('backend') == 'metadata' else 'legacy_png',
        "model_input_sizes": {name: cfg_dict.get(name, {}).get('img_size') for name in ('cv', 'padim')},
        "code_revision": get_code_revision(),
        "full_config_hash": full_config_hash,
        "preprocessing_hash": preprocessing_hash,
        "manifest_hash": manifest_hash,
        "splits_hash": splits_hash,
        "label_roles_hash": label_roles_hash,
        "train_samples_hash": train_samples_hash,
        "pretrained_weight_identifier": PRETRAINED_WEIGHT_IDENTIFIER,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "notes": extra_notes or [
            "Phase 2 strictly enforces group-disjoint splits and locked fingerprints.",
            "Normal validation calibration is held-out from test set.",
        ],
    }
    return metadata


def save_run_metadata(metadata: Dict[str, Any], output_path: Union[str, Path]) -> None:
    output_path = Path(output_path)
    atomic_save(output_path, lambda tmp: tmp.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"))


def load_run_metadata(input_path: Union[str, Path]) -> Dict[str, Any]:
    input_path = Path(input_path)
    if not input_path.is_file():
        raise FileNotFoundError(f"Run metadata not found: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_fingerprint(
    artifact_metadata: Dict[str, Any],
    expected_hashes: Dict[str, Any],
    context: str = "Artifact",
) -> None:
    """
    Verifies that artifact metadata matches expected hashes and schema version.
    Raises ValueError on mismatch with a descriptive error message.
    """
    art_schema = artifact_metadata.get("schema_version")
    if art_schema is not None and str(art_schema) != SCHEMA_VERSION:
        raise ValueError(
            f"[{context}] Schema version mismatch: expected {SCHEMA_VERSION}, got {art_schema}"
        )

    if "input_shape" in artifact_metadata and "input_shape" in expected_hashes:
        exp_shape = list(expected_hashes["input_shape"])
        got_shape = list(artifact_metadata["input_shape"])
        if exp_shape != got_shape:
            raise ValueError(
                f"[{context}] Input shape mismatch: expected {exp_shape}, got {got_shape}"
            )

    check_keys = [
        "full_config_hash",
        "preprocessing_hash",
        "manifest_hash",
        "splits_hash",
        "train_samples_hash",
    ]
    for k in check_keys:
        exp_val = expected_hashes.get(k)
        art_val = artifact_metadata.get(k)
        if exp_val and (art_val or expected_hashes.get('roi_schema_version') == 'source-roi-v1') and exp_val != art_val:
            raise ValueError(
                f"[{context}] Provenance hash mismatch for '{k}':\n"
                f"  Expected: {exp_val}\n"
                f"  Found:    {art_val}\n"
                f"Artifact was generated with different config, data, or split."
            )
