# Source-video ROI pipeline

Phase 1 computes segmentation, pose tracking, liquid level and quality once. Its existing per-frame JSONL now carries the `source-roi-v1` reconstruction contract. Phase 2 manifests reference those files and original videos. `SampleLoader` routes training, calibration, evaluation and debug exports through `ROIReader`. Phase 3 uses the same reader with sequentially decoded source frames. Annotation JSON continues to supply **labels and selected frames**, not authoritative geometry.

## Geometry and schema

All frame indices are zero-based. Image arrays are BGR `uint8`, masks are `uint8` 0/255, and weights are `float32` in [0,1], exactly zero outside the valid mask.

| JSONL field | Meaning / coordinate system |
|---|---|
| `schema_version` | `source-roi-v1`; incompatible/missing versions are rejected |
| `video_path`, `video`, `video_id` | Absolute source locator, dataset-relative path, stable hash of relative path |
| `source_sha256` | SHA-256 of original video content; detects changed/copy-duplicated sources |
| `frame_idx`, `timestamp_ms` | Source frame index and decoder timestamp in milliseconds |
| `source_size`, `source_fps`, `source_frame_count` | Original [width,height], frame rate, total source frames |
| `bottle_id`, `tracking` | Track identity, smoothed pose, confidence, missed/predicted tracking status |
| `bottle_bbox` | Source pixels [x,y,width,height] |
| `smoothed_center`, `smoothed_width`, `smoothed_height`, `smoothed_angle_deg` | Source-pixel geometry and existing OpenCV rotation convention; notebook also exposes center_x/center_y |
| `alignment`, `reference_size` | Source-to-reference 2x3 affine matrix; reference [width,height] |
| `liquid_level_y` | Liquid surface row on the reference grid |
| `source_mask`, `mask_encoding` | Lossless source silhouette: row-major binary mask, NumPy big-bit-order packbits, zlib, base64 |
| `preprocessing`, `preprocessing_hash` | Frozen full Phase 1 configuration and stable sorted-JSON SHA-256 |
| `quality_ok`, `quality_reasons` | Original acceptance/rejection result, including clipping/padding/pose/liquid failures |
| `opencv_version` | Library version used for extraction |

Other existing scalar diagnostics remain available. Rejected frames remain in JSONL for audit but are excluded from training manifests and cannot be loaded as accepted ROIs. RGB pixels and full floating-point masks are never embedded.

For target `(W,H)` and reference `(Wr,Hr)`, reconstruction uses `M_target = diag(W/Wr, H/Hr) @ M_reference`. Both linear coefficients and translation are scaled. This preserves the existing origin-anchored affine convention, rather than reusing an unscaled 256x512 matrix.

The source silhouette is warped to the reference grid with nearest-neighbor sampling. The original `create_liquid_masks` generates hard exclusions and soft weights there. Binary masks then use nearest-neighbor resizing; weights use linear resizing and are zeroed outside the resized valid mask. Images are warped **directly from original video pixels** with linear interpolation and zero padding. No intermediate PNG or resized reference image supplies model pixels.

This deliberate mask policy freezes the original wall, surface and bottom exclusion decisions and gives exact legacy equivalence at reference resolution. Higher-resolution images contain additional source detail; mask precision remains limited by the original segmentation and geometry reference grid. Increasing model resolution does not improve segmentation accuracy.

## Configuration and commands

Run these commands from `kien/` in PowerShell, with the `nckh` Conda environment already activated. Use `python` directly for every command. The UTF-8 setting helps with Vietnamese paths in Windows terminals.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python -m scripts.phase2.export --config configs/phase2_baselines.yaml
python -m scripts.phase2.audit --config configs/phase2_baselines.yaml
python -m scripts.phase2.split --config configs/phase2_baselines.yaml
python -m scripts.phase2.fit_cv --config configs/phase2_baselines.yaml
python -m scripts.phase2.fit_padim --config configs/phase2_baselines.yaml
python -m scripts.phase2.calibrate --config configs/phase2_baselines.yaml
python -m scripts.phase2.evaluate --config configs/phase2_baselines.yaml
python phase3_frame_benchmark.py --config configs/phase2_baselines.yaml --no-unverified
```

The first command runs the shared **Phase 1** algorithms for all discovered videos and stores `<run>/dataset/metadata/*_frames.jsonl`. Its location under `scripts.phase2` preserves the existing entry point. Full videos are processed by default. `--max-frames 60` is an explicit smoke-test limit; a partial export cannot silently be reused as a complete export. Existing metadata is never replaced.

Alternatively, run notebook 01 in `nckh`; its default output is `output/phase1_roi_metadata_v1/reports/`. `save_canonical=True` and `save_debug_video=True` enable optional notebook visual exports. For CLI exports, set `dataset.export_png: true` before creating a fresh run. Keep existing outputs.

The default YAML uses `dataset.backend: metadata` and a new run ID `phase2_metadata_v1`. `cv.img_size` and `padim.img_size` are independently configurable **[height,width]** values. Keep `preprocessing.canonical_bottle_*` unchanged when varying model resolution: they describe the geometry reference.

To run another resolution, copy the YAML to `configs/phase2_highres.yaml`, set a new `run_id`, and change either model's `img_size` (for example `[1024,512]`). Reuse geometry instead of detection:

```powershell
python -m scripts.phase2.export --config configs/phase2_highres.yaml --reuse-run output/phase2_baselines/phase2_metadata_v1
python -m scripts.phase2.split --config configs/phase2_highres.yaml
```

Then repeat fit, calibrate, evaluate and benchmark with that config. A notebook Phase 1 export can similarly be reused with `--reuse-run output/phase1_roi_metadata_v1`. Reuse copies only JSONL for metadata runs. Do not reuse checkpoints or thresholds across resolutions.

## Loader API and resources

```python
from pathlib import Path
from src.phase1.roi import ROIReader
from src.phase2.manifest import load_manifest_jsonl

base = Path('output/phase2_baselines/phase2_metadata_v1/dataset')
record = load_manifest_jsonl(base / 'manifest.jsonl')[0]
with ROIReader() as reader:
    small = reader.get_roi(record, base, output_size=(256, 512))
    large = reader.get_roi(record, base, output_size=(512, 1024))
    # image, mask, weight, bottle_mask, canonical_bottle, rotation_matrix, metadata
```

`ROIReader` retains one open video decoder, reuses sequential reads, seeks only when needed, bounds metadata caching to one video, and verifies file hashes per path/size/mtime identity. Pickling discards captures and caches; process changes reset decoder handles. `CanonicalLiquidDataset(..., img_size=(H,W))` supports PyTorch workers and optional RGB tensor transforms without changing BGR samples. Use `close()` or a context manager for explicitly managed readers/loaders.

Absolute source paths are retained for unambiguous local loading. If sources move, create a new metadata copy with updated locators and regenerate manifest/provenance; geometry need not be redetected. Preserve content hashes and use a new run.

## Provenance and migration

Manifest rows contain metadata path/hash/version, source content hash and preprocessing hash. Run metadata hashes the full YAML (including both input sizes), manifest, splits and selected training IDs; it also records the ROI schema and model input sizes. Checkpoints and thresholds retain these fingerprints. Sources and JSONL are verified when loaded; changed configurations fail before training/scoring. Existing checkpoint/threshold files and locked split runs are protected from replacement. Same-source duplicate videos are rejected, and existing group-disjoint/normal-only split and calibration rules remain active.

Existing PNG datasets and their checkpoints remain usable with the original configuration. `configs/phase2_baselines_legacy.yaml` preserves the previous YAML exactly; the existing four-model study now explicitly selects it. A missing `dataset` block retains legacy PNG behavior. To create another legacy run, set `dataset.backend: legacy_png`, use a new run ID and refit/calibrate.

```powershell
python phase3_frame_benchmark.py --config configs/phase2_baselines_legacy.yaml --run-id phase2_run_02 --output-dir output/phase3_legacy_recheck --max-frames 20
```

Old JSONL containing only boxes/pose or annotation JSON cannot recover the exact silhouette. Such exports require a **one-time new Phase 1 extraction**. Old checkpoints are not silently relabelled as metadata checkpoints, even when the reference-size pixels compare exactly. New metadata experiments require fitting and calibration with new provenance.

Phase 3 scores only accepted geometry present in the chosen manifest. Selected annotation frames without it are recorded as failures, not reconstructed by rerunning segmentation. Existing evaluation scopes and train/validation leakage exclusions are preserved. Additional model-family benchmark workflows retain their frozen legacy study configuration.

## Validation

```powershell
python -m pytest tests/test_roi_metadata.py -q
python -m scripts.phase2.validate_roi --video "data/bình thường/IMG_0937.MOV" --max-frames 60 --report docs/roi_validation_real.json
```

The real-video audit exports into a temporary directory and confirms no PNG/NPZ dataset is required. For frames 0, 1 and 2 of `IMG_0937.MOV`, reconstruction at 256x512 matched both the existing Phase 1 computation and saved legacy PNGs: image MAE/max error 0, hard-mask IoU 1, weight max error 0. It also reconstructed 512x1024 and 128x256. All 60 sampled frames passed the original quality gate. See `roi_validation_real.json` for measured metadata size and results.

The synthetic integration test uses actual small CV and PaDiM fits at different input sizes, calibration, evaluation and Phase 3 scoring. It also checks Windows DataLoader spawning, tampered metadata, changed config rejection, quality filtering, frame seeks, JSON serialization, padding and partial-export reuse. Full real-data training and a complete benchmark were deliberately not run.

Final full-suite result: **39 passed, 1 failed** (the existing saved-pilot count assertion described below). All three notebook code-cell sources parsed with Python AST, changed Python modules compiled, and `git diff --check` passed.

One existing artifact-dependent suite assertion expects 4,741 rows per primary model in the saved pilot study, while the local saved PaDiM artifact contains 3,107. Its provenance loads successfully with the frozen legacy config; this data/count mismatch is unrelated to ROI reconstruction and is not hidden by changing test expectations or experiment outputs.

Only small missing packages (`pytest`, `tabulate`, the latter required by existing pandas Markdown reports) were installed in `nckh`. Major dependencies were not upgraded. Verified versions: OpenCV 5.0.0, NumPy 2.4.6, PyTorch 2.11.0+cu128.

## Changed files

All paths below are relative to `kien/`.

| File | Change |
|---|---|
| `src/phase1/roi.py` | Metadata encoder, source/mask reconstruction, process-safe decoder and identity checks |
| `src/phase2/dataset.py` | Shared metadata/PNG sample loader and configurable dataset resolution |
| `src/phase2/manifest.py` | Metadata discovery/validation, duplicate-source protection, expanded record contract |
| `src/phase2/provenance.py` | Current-input validation, model-size/schema recording, stricter metadata fingerprints |
| `src/phase2/cv_reference.py` | Clear image/mask resolution compatibility errors |
| `src/phase2/padim_adapter.py` | Reject metadata input sizes differing from fitted checkpoint |
| `src/phase2/detected_frames.py` | Reconstruct optional detection previews without requiring input PNGs |
| `scripts/phase2/export.py` | Metadata-first default YAML workflow, full-video default, explicit legacy/debug path and metadata reuse |
| `scripts/phase2/split.py` | Discover JSONL samples, preserve split logic, protect locked runs |
| `scripts/phase2/fit_cv.py` | Model-sized shared loading, provenance validation, protect existing checkpoint |
| `scripts/phase2/fit_padim.py` | Model-sized shared loading, provenance validation, protect existing checkpoint |
| `scripts/phase2/calibrate.py` | Shared loading at each model size, checked checkpoints, complete threshold fingerprints |
| `scripts/phase2/evaluate.py` | Shared loading/checked artifacts, consistent timing, honest optional coverage reporting |
| `scripts/phase2/validate_roi.py` | Reproducible small real-video export and legacy-equivalence audit |
| `phase3_frame_benchmark.py` | Shared metadata geometry, independent model sizes, explicit legacy config selection |
| `annotate_frames.py` | Clarify annotation-versus-ROI responsibilities without changing labels/UI |
| `configs/phase2_baselines.yaml` | New metadata run, backend and CV input-size settings |
| `configs/phase2_baselines_legacy.yaml` | Exact preserved previous YAML for existing artifacts |
| `configs/frame_anomaly_models.yaml` | Point the existing pilot study at its frozen legacy YAML |
| `notebooks/01_dynamic_liquid_roi_phase1.ipynb` | Metadata export, optional PNG/debug video, exclusive writes, updated preview/batch workflow |
| `notebooks/02_canonical_anomaly_baselines_phase2.ipynb` | Metadata orchestration/reuse, current config/run examples and variable-size explanations |
| `notebooks/03_full_frame_level_benchmark.ipynb` | Explain shared geometry, model resolution and annotation roles |
| `tests/test_roi_metadata.py` | Reconstruction, resource/identity, export and actual end-to-end smoke tests |
| `requirements.txt` | Declare the small test/report dependencies already needed for validation |
| `README.md` | Link the new workflow and migration guide |
| `docs/ROI_METADATA_PLAN.md` | Implementation decisions and review focus |
| `docs/ROI_METADATA.md` | Schema, loader, commands, migration, validation and file inventory |
| `docs/roi_validation_real.json` | Small measured real-source/legacy comparison report |
