#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NCKH Phase 3: full inference on annotated MOV source frames.

Place in kien/ alongside annotate_frames.py and run through notebook 03 or CLI.
Uses the user's existing src.phase2 CVReferenceModel, MaskAwarePaDiM, and scoring.
No training and no raw-frame export. Phase 1 pose/level metadata is reused.

Updated for latest Phase 1/2 notebooks (2026-10-22).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import unicodedata
import warnings
import time

import cv2
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, f1_score, roc_auc_score,
                             average_precision_score)

from annotate_frames import (PreprocessConfig, BottleSegmenter, align_canonical,
                             create_liquid_masks, build_temporal_median_background,
                             config_fingerprint)
from src.phase1.adapter import read_image, read_mask
from src.phase2.cv_reference import CVReferenceModel
from src.phase2.padim_adapter import MaskAwarePaDiM
from src.phase2.scoring import pool_anomaly_map

ARTIFACT_MODELS = ('CV_Reference', 'PaDiM')
ABLATION_MODELS = ('CV_Gradient', 'CV_DoG')
MODELS = ARTIFACT_MODELS + ABLATION_MODELS
TEST_SPLITS = {'test_normal', 'test_anomaly'}
EXPLORATORY_SPLITS = {'unlabeled_review', 'unverified'}
TRAIN_SPLITS = {'train_normal', 'val_calibration'}


from src.phase1.roi import ROIReader, file_hash
from src.phase2.dataset import SampleLoader


def norm(s: str) -> str:
    s = unicodedata.normalize('NFC', str(s)).replace('\\', '/').strip().casefold()
    while s.startswith('./'):
        s = s[2:]
    return '/'.join(p for p in s.split('/') if p and p != '.')


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False, default=str), encoding='utf-8')
    tmp.replace(path)


def get_run_dir(project: Path, cfg: dict, run_id: str) -> Path:
    base = Path(cfg.get('paths', {}).get('output_base_dir', 'output/phase2_baselines'))
    if not base.is_absolute():
        base = project / base
    return base / run_id


def annotation_data(annotations_dir: Path, data_dir: Path) -> tuple[dict, list[dict]]:
    docs = {}
    skipped = []
    candidates = sorted(p for p in annotations_dir.rglob('*.json') if '_cache' not in p.parts)
    if not candidates:
        raise FileNotFoundError(f'Không có annotation JSON: {annotations_dir}')
    for path in candidates:
        d = json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(d, dict) or not isinstance(d.get('source_video'), dict) or not isinstance(d.get('frames'), list):
            # JSON auxiliary reports are not annotations.
            continue
        info = d['source_video']
        rel = info.get('relative_path')
        if not isinstance(rel, str) or not rel or Path(rel).is_absolute() or '..' in rel.replace('\\','/').split('/'):
            raise ValueError(f'Đường dẫn video thiếu hoặc không an toàn trong {path}: {rel}')
        key = norm(rel)
        if key in docs:
            raise ValueError(f'Trùng JSON video {rel}: {docs[key]["json_path"]} và {path}. Chỉ giữ 1 bản có hiệu lực.')
        source = data_dir.joinpath(*rel.replace('\\', '/').split('/'))
        if not source.is_file():
            raise FileNotFoundError(f'MOV gốc không tồn tại: {source} (JSON {path})')
        stat = source.stat()
        if info.get('file_size_bytes') is not None and stat.st_size != int(info['file_size_bytes']):
            raise ValueError(f'Độ dài MOV đã thay đổi: {source}. Dừng để tránh nhãn sai frame.')
        if info.get('mtime_ns') is not None and stat.st_mtime_ns != int(info['mtime_ns']):
            warnings.warn(f'MOV {rel}: mtime đổi (copy GitHub/Drive?). Đã xác nhận kích thước; nên kiểm tra hash nếu nghi ngờ file bị thay.')
        if d.get('frame_index_base', 0) != 0:
            raise ValueError(f'Only 0-based frame indices accepted: {path}')
        cfg_raw = d.get('preprocess_config')
        if not isinstance(cfg_raw, dict):
            raise ValueError(f'Thiếu preprocess_config để tái tạo ROI: {path}')
        valid_keys = {f.name for f in fields(PreprocessConfig)}
        unknown = set(cfg_raw) - valid_keys
        if unknown:
            raise ValueError(f'Unknown Phase1 config fields in {path}: {sorted(unknown)}')
        prepared = {k: tuple(v) if isinstance(getattr(PreprocessConfig(), k), tuple) else v
                    for k, v in cfg_raw.items()}
        cfg1 = PreprocessConfig(**prepared)
        expected_hash = d.get('preprocess_config_hash')
        actual_hash = config_fingerprint(cfg1)
        if expected_hash and expected_hash != actual_hash:
            raise ValueError(f'Preprocess config fingerprint mismatch: {path}. Kiểm tra annotate_frames.py và metadata.')
        entries = {}
        for f in d.get('frames', []):
            if not isinstance(f, dict) or 'frame_idx' not in f:
                continue
            idx = int(f['frame_idx'])
            if idx < 0 or idx in entries:
                raise ValueError(f'Frame trùng hoặc âm trong {path}: {idx}')
            entries[idx] = f
        selected = {i: f for i, f in entries.items() if f.get('selected') is True and type(f.get('label')) is int and f['label'] in (0,1)}
        for i, f in entries.items():
            if i not in selected:
                skipped.append({'video': rel, 'frame_idx': i, 'reason': 'not_selected_or_invalid_label'})
        docs[key] = dict(source=source, source_info=info, rel=rel, json_path=path,
                         cfg=cfg1, cfg_hash=actual_hash, selected=selected,
                         reviewed_total=len(entries))
    if not docs:
        raise ValueError(f'Không tìm thấy JSON annotation hợp lệ (source_video + frames) trong {annotations_dir}')
    return docs, skipped


def manifest_splits(manifest_path: Path) -> dict[str, dict]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f'Không tìm thấy Phase 2 manifest: {manifest_path}')
    records = [json.loads(line) for line in manifest_path.read_text(encoding='utf-8').splitlines() if line.strip()]
    output = {}
    for r in records:
        v = norm(r.get('video_relpath', ''))
        if not v:
            continue
        split = r.get('split', 'unknown')
        key = (v, r.get('video_id'))
        if v in output and output[v]['split'] != split:
            raise ValueError(f'Video có nhiều split: {v}')
        output[v] = {'split': split, 'video_id': str(r.get('video_id', v)), 'group_id': str(r.get('group_id', r.get('video_id', v)))}
    return output


def determine_split(key: str, split_records: dict[str, dict]) -> tuple[str, str, str]:
    # Match full relpath first; manifest may have prefixed data/ or external paths.
    candidates = [(k, v) for k, v in split_records.items() if k == key or k.endswith('/' + key) or key.endswith('/' + k)]
    if len(candidates) == 1:
        _, rec = candidates[0]
        return rec['split'], rec['video_id'], 'full_path'
    if len(candidates) > 1:
        return 'ambiguous', '', 'multiple_path_matches'
    # Filename match ONLY used for conservative train/val leakage blocking;
    # a basename cannot certify holdout identity.
    matches = [(k, v) for k, v in split_records.items() if k.split('/')[-1] == key.split('/')[-1]]
    if matches:
        if any(v['split'] in TRAIN_SPLITS for _, v in matches):
            return 'possible_train_val', '', 'basename_matches_training_video'
        return 'unverified', '', 'basename_only_match'
    return 'unverified', '', 'absent_from_phase2_manifest'


def validate_artifact_provenance(artifact_meta: dict, run_meta: dict, model: str) -> None:
    for name in ('run_id', 'full_config_hash', 'preprocessing_hash', 'manifest_hash', 'splits_hash', 'train_samples_hash'):
        a, b = artifact_meta.get(name), run_meta.get(name)
        if b is not None and a != b:
            raise ValueError(f'{model}: provenance mismatch {name}: artifact={a}, run_meta={b}')


def check_current_phase2_provenance(cfg2: dict, manifest_path: Path, splits_path: Path,
                                    run_meta: dict, thresholds: dict, run_id: str) -> None:
    """Fail fast on stale training/calibration artifacts after Phase 2 reruns.

    Phase2.provenance.compute_dict_hash uses default json separators, unlike
    annotate_frames.config_fingerprint, so hashes must not be interchanged.
    """
    def sha_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1024*1024), b''):
                h.update(block)
        return h.hexdigest()
    expected = {
        'full_config_hash': hashlib.sha256(json.dumps(cfg2, sort_keys=True, ensure_ascii=False).encode('utf-8')).hexdigest(),
        'manifest_hash': sha_file(manifest_path),
        'splits_hash': sha_file(splits_path),
    }
    if run_meta.get('run_id') != run_id:
        raise ValueError(f'Run mismatch: run_metadata.json has {run_meta.get("run_id")} but selected {run_id}')
    for key, actual in expected.items():
        if run_meta.get(key) != actual:
            raise ValueError(
                f'Phase 2 stale metadata: {key} mismatch with current {"config" if key=="full_config_hash" else key}. '
                'Kiểm tra đã chạy scripts.phase2.split và fit/calibrate lại khi đổi data/config hay chưa; '
                'KHÔNG sửa hash thủ công.'
            )
    if thresholds.get('run_id') != run_id:
        raise ValueError(f'thresholds.json belongs to run {thresholds.get("run_id")}, not {run_id}')
    for name in ARTIFACT_MODELS:
        t = thresholds.get(name, {})
        if not isinstance(t, dict) or not isinstance(t.get('frame_threshold'), (float,int)):
            raise ValueError(f'Missing frame_threshold for {name} in thresholds.json')
        if not np.isfinite(float(t['frame_threshold'])):
            raise ValueError(f'Invalid frame_threshold for {name}: {t["frame_threshold"]}')
        provenance = t.get('provenance_hashes', {})
        for key in expected:
            if provenance.get(key) != run_meta.get(key):
                raise ValueError(f'Stale calibration threshold for {name}: mismatch in {key}; rerun calibration')


def inspect_phase1_consistency(cfg1: PreprocessConfig, cfg2: dict) -> list[str]:
    """Warning for a possibly different crop/mask than the one used during Phase2 training."""
    old = cfg2.get('preprocessing', {})
    if not isinstance(old, dict):
        return ['Phase2.preprocessing is not a mapping; cannot compare preprocessing.']
    mismatches=[]
    for key, value in old.items():
        if hasattr(cfg1, key):
            a=getattr(cfg1,key)
            if isinstance(a,(tuple,list)) and isinstance(value,(tuple,list)):
                matches=list(a)==list(value)
            else:
                matches=a==value
            if not matches:
                mismatches.append(f'{key}: annotation={a!r}; phase2={value!r}')
    return mismatches


def reconstruct_roi(frame: np.ndarray, annotation: dict, cfg1: PreprocessConfig,
                    segmenter: BottleSegmenter) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vals = [annotation.get(n) for n in ('smoothed_center', 'smoothed_angle_deg', 'smoothed_width', 'smoothed_height', 'liquid_level_y')]
    if any(v is None for v in vals):
        raise ValueError('Thiếu smoothed pose hoặc liquid_level_y trong JSON')
    center, angle, width, height, level = vals
    seg = segmenter.segment(frame)
    if seg['mask'] is None or not np.any(seg['mask']):
        raise ValueError('Segmenter không nhận được mask từ MOV gốc')
    aligned = align_canonical(frame, seg['mask'], {'center':center,'angle':angle,'width':width,'height':height}, cfg1)
    annotated_matrix = annotation.get('rotation_matrix')
    if annotated_matrix is not None and not np.allclose(np.asarray(annotated_matrix), aligned['rotation_matrix'], rtol=1e-5, atol=2e-4):
        raise ValueError('Affine transform không khớp JSON annotation')
    mask, weights, _, ratio = create_liquid_masks(aligned['canonical_bottle_mask'], int(round(level)), cfg1)
    if np.count_nonzero(mask) < 100:
        raise ValueError('Liquid ROI rỗng hoặc ít hơn 100 pixel hợp lệ')
    roi = cv2.bitwise_and(aligned['canonical_bottle'], aligned['canonical_bottle'], mask=mask)
    return roi, mask, aligned['canonical_bottle']


def metric_row(frame: pd.DataFrame, model: str, subset: str) -> dict:
    base = {'model': model, 'subset': subset, 'n': len(frame), 'positive': int((frame.label==1).sum()),
            'negative': int((frame.label==0).sum())}
    if frame.empty:
        return {**base, **{k: None for k in ('tn','fp','fn','tp','precision','recall','specificity','f1','accuracy','balanced_accuracy','auroc','auprc')}}
    y=frame.label.to_numpy(dtype=int); pred=frame.pred.to_numpy(dtype=int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    two=len(set(y))==2
    return {**base,'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp),
            'precision':float(precision_score(y,pred,zero_division=0)),
            'recall':float(recall_score(y,pred,zero_division=0)),
            'specificity': float(tn/(tn+fp)) if tn+fp else None,
            'f1':float(f1_score(y,pred,zero_division=0)),
            'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)) if two else None,
            'auroc':float(roc_auc_score(y,frame.score)) if two else None,
            'auprc':float(average_precision_score(y,frame.score)) if two else None}


def calibrate_cv_ablations(run_dir: Path, cv: CVReferenceModel,
                          primary: str, top_k: int, top_pct: float,
                          quantile: float) -> tuple[dict[str, float], int]:
    """Lock CV cue thresholds using normal validation frames only."""
    if not 0 < quantile < 1:
        raise ValueError(f'Invalid frame calibration quantile: {quantile}')
    dataset = (run_dir/'dataset').resolve()
    records = [json.loads(line) for line in (dataset/'manifest.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    values = {name: [] for name in ABLATION_MODELS}
    loader = SampleLoader(dataset, cv.median_intensity.shape if hasattr(cv, 'median_intensity') else None)
    for record in records:
        if record.get('split') != 'val_calibration':
            continue
        if record.get('label') != 'normal' or record.get('label_status') != 'confirmed':
            raise ValueError(f'Validation record is not confirmed normal: {record.get("sample_id")}')
        cv.reset_temporal_state()
        image, mask = loader.pair(record)
        predicted = cv.predict(image, mask)
        for name, cue in (('CV_Gradient', 'gradient_residual'), ('CV_DoG', 'dog_residual')):
            pooled = pool_anomaly_map(predicted[cue], predicted['inspectable_mask'],
                                      primary=primary, top_k=top_k, top_pct=top_pct)
            score = pooled['score_primary']
            if score is None or not np.isfinite(score):
                raise ValueError(f'Uninspectable validation frame: {record.get("sample_id")}')
            values[name].append(float(score))
    if not values['CV_Gradient']:
        raise ValueError('No confirmed normal validation frames for CV ablation thresholds')
    return {name: float(np.quantile(scores, quantile)) for name, scores in values.items()}, len(values['CV_Gradient'])


def run_benchmark(project_dir: str | Path, run_id: str | None = None,
                  data_dir: str | Path | None = None, annotations_dir: str | Path | None = None,
                  output_dir: str | Path | None = None, max_frames: int | None = None,
                  include_unverified: bool = True, include_train_val: bool = False,
                  verbose: bool = True, padim_device: str | None = None, config_path: str | Path | None = None) -> dict[str, Any]:
    """Run inference on selected annotations; return output paths, counts & headline metrics."""
    project = Path(project_dir).resolve()
    config_file = Path(config_path).resolve() if config_path else project/'configs'/'phase2_baselines.yaml'
    if not config_file.is_file():
        raise FileNotFoundError(f'No Phase2 YAML config: {config_file}')
    cfg2 = yaml.safe_load(config_file.read_text(encoding='utf-8')) or {}
    run_id = str(run_id or cfg2.get('run_id','phase2_run_02'))
    run_dir = get_run_dir(project, cfg2, run_id)
    models_dir=run_dir/'artifacts'
    for filename in ('cv_reference.npz','padim_stats.pt','thresholds.json'):
        if not (models_dir/filename).is_file():
            raise FileNotFoundError(f'Chưa có artifact Phase 2: {models_dir/filename}')
    data = Path(data_dir).resolve() if data_dir else (project/'data' if (project/'data').is_dir() else project/'dataset')
    annotations = Path(annotations_dir).resolve() if annotations_dir else project/'annotations'
    output = Path(output_dir).resolve() if output_dir else project/'output'/'phase3_frame_benchmark'/run_id
    output.mkdir(parents=True, exist_ok=True)
    docs,skipped = annotation_data(annotations,data)
    manifest_file = run_dir/'dataset'/'manifest.jsonl'
    splits_file = run_dir/'dataset'/'splits.json'
    run_meta_file = run_dir/'run_metadata.json'
    for required in (manifest_file, splits_file, run_meta_file):
        if not required.is_file():
            raise FileNotFoundError(f'Thiếu hồ sơ Phase 2 để xác minh split/provenance: {required}')
    manifest = manifest_splits(manifest_file)
    thresholds=json.loads((models_dir/'thresholds.json').read_text(encoding='utf-8'))
    run_meta=json.loads(run_meta_file.read_text(encoding='utf-8'))
    check_current_phase2_provenance(cfg2, manifest_file, splits_file, run_meta, thresholds, run_id)
    cv=CVReferenceModel(); cv.load(models_dir/'cv_reference.npz')
    padim=MaskAwarePaDiM(device=padim_device or cfg2.get('padim',{}).get('device','cpu'))
    padim.load(models_dir/'padim_stats.pt')
    validate_artifact_provenance(cv.metadata,run_meta,'CV_Reference')
    validate_artifact_provenance(padim.metadata,run_meta,'PaDiM')
    metadata_mode = cfg2.get('dataset', {}).get('backend') == 'metadata'
    roi_reader = ROIReader()
    geometry_records = {}
    if metadata_mode:
        for line in manifest_file.read_text(encoding='utf-8').splitlines():
            record = json.loads(line)
            if not record.get('roi_metadata_path'):
                raise ValueError('Metadata checkpoint requires metadata manifest')
            identity = (norm(record['video_relpath']), record['frame_idx'])
            if identity in geometry_records:
                raise ValueError('Ambiguous per-frame ROI geometry')
            geometry_records[identity] = record
        if tuple(cfg2['padim']['img_size']) != tuple(padim.img_size) or tuple(cfg2['cv']['img_size']) != cv.median_intensity.shape:
            raise ValueError('Model input resolution mismatch; retrain/recalibrate')
    elif cv.median_intensity.shape != tuple(padim.img_size):
        raise ValueError('Legacy benchmark requires matching CV and PaDiM sizes')
    cvcfg=cfg2.get('cv',{}).get('cues',{})
    cue_weights={k: float(cvcfg.get(k,{}).get('weight', 1 if k=='intensity' else 0))
                 for k in ('intensity','gradient','dog','temporal')}
    if cue_weights['temporal'] != 0:
        raise ValueError('CV temporal cue >0: inference thưa có thể khác Phase2. Tắt temporal theo đúng config đã calibration hoặc xây dựng dense-state scoring riêng.')
    cal_cfg=cfg2.get('calibration',{})
    p_pool=thresholds.get('primary_pooling', 'max')
    top_k=int(cal_cfg.get('top_k',50)); top_pct=float(cal_cfg.get('top_pct',0.01))
    for model in ARTIFACT_MODELS:
        if model not in thresholds or 'frame_threshold' not in thresholds[model]:
            raise ValueError(f'Thiếu ngưỡng frame của {model} trong thresholds.json')
    ablation_thresholds, ablation_calibration_n = calibrate_cv_ablations(
        run_dir, cv, p_pool, top_k, top_pct, float(cal_cfg.get('frame_quantile', 0.99)))
    frame_thresholds = {name: float(thresholds[name]['frame_threshold']) for name in ARTIFACT_MODELS}
    frame_thresholds.update(ablation_thresholds)
    per_video=[]; results=[]; failures=[]; excluded=[]; preprocessing_warnings=[]
    plan=[]
    for key, doc in sorted(docs.items()):
        split, old_vid, how=determine_split(key,manifest)
        cfg_mismatch = [] if metadata_mode else inspect_phase1_consistency(doc['cfg'], cfg2)
        if cfg_mismatch:
            preprocessing_warnings.append({'video': doc['rel'], 'differences': cfg_mismatch})
            # Do not claim the preprocessed samples are equivalent to fitted model input.
            warnings.warn(f'{doc["rel"]}: Phase1 crop/config != Phase2 training config: {cfg_mismatch[:3]}')
        eligible = (split in TEST_SPLITS or (split in EXPLORATORY_SPLITS and include_unverified) or (include_train_val and split in TRAIN_SPLITS))
        # Possible train/val never gets included by unverified flag.
        if split in ('ambiguous','possible_train_val'):
            eligible=False
        n=len(doc['selected'])
        per_video.append({'video':doc['rel'],'split':split,'split_match_method':how,'selected':n,
                          'included':bool(eligible),'scored':0,'errors':0,'phase2_video_id':old_vid, 'preprocess_matches_phase2':not bool(cfg_mismatch)})
        if n and eligible:
            plan.append((key,doc,per_video[-1]))
        elif n:
            excluded.append({'video':doc['rel'],'split':split,'reason':how,'selected_frames':n})
    if verbose:
        print(f'Phase3: {len(docs)} annotated videos; {sum(len(x["selected"]) for x in docs.values())} selected frames; {len(plan)} eligible videos')
        print('Run:',run_dir,'\nOutput:',output)
    processed=0
    for key,doc,summary in plan:
        if max_frames is not None and processed>=max_frames:
            break
        cv.reset_temporal_state()
        cfg1=doc['cfg']
        segmenter = None
        if metadata_mode:
            video_records = [r for (video_key, _), r in geometry_records.items() if video_key == key]
            if video_records and file_hash(doc['source']) != video_records[0]['source_sha256']:
                raise ValueError('Annotated video content differs from ROI metadata source')
        else:
            if (cfg1.canonical_bottle_height,cfg1.canonical_bottle_width) != tuple(padim.img_size):
                raise ValueError(f'{doc["rel"]}: canonical input size does not match fitted PaDiM checkpoint')
            if cfg1.segmentation_mode == 'temporal_median':
                bg=build_temporal_median_background(doc['source'],cfg1)
            else: bg=None
            segmenter=BottleSegmenter(bg,cfg1)
        selected=doc['selected']
        needed=set(selected)
        if not needed: continue
        last=max(needed)
        capture=cv2.VideoCapture(str(doc['source']))
        if not capture.isOpened():
            raise RuntimeError(f'Không đọc được video MOV/HEVC: {doc["source"]}')
        idx=0; started=time.perf_counter()
        try:
            while idx<=last and needed:
                if max_frames is not None and processed>=max_frames: break
                ok,frame=capture.read()
                if not ok: break
                if idx in needed:
                    processed+=1
                    ann=selected[idx]
                    try:
                        if metadata_mode:
                            record = geometry_records.get((key, idx))
                            if record is None:
                                raise ValueError('Missing accepted Phase 1 ROI metadata for selected frame; export geometry first')
                            sample = roi_reader.get_roi(record, run_dir/'dataset', tuple(cv.median_intensity.shape[::-1]), frame=frame)
                            roi, mask = sample['image'], sample['mask']
                            padim_sample = roi_reader.get_roi(record, run_dir/'dataset', tuple(padim.img_size[::-1]), frame=frame)
                            padim_roi, padim_mask = padim_sample['image'], padim_sample['mask']
                        else:
                            roi,mask,_=reconstruct_roi(frame,ann,cfg1,segmenter)
                            padim_roi, padim_mask = roi, mask
                        t0=time.perf_counter()
                        cv_res=cv.predict(roi,mask, video_id=key,
                                          bottle_id=int(ann.get('bottle_id') or 0),
                                          timestamp_ms=float(ann.get('timestamp_ms') or 0),
                                          cue_weights=cue_weights)
                        cv_ms=(time.perf_counter()-t0)*1000
                        t0=time.perf_counter()
                        padim_res=padim.predict(padim_roi,padim_mask)
                        padim_ms=(time.perf_counter()-t0)*1000
                        completed_frame_rows=[]
                        variants = (
                            ('CV_Reference', cv_res['anomaly_map'], cv_res['inspectable_mask'], cv_ms),
                            ('PaDiM', padim_res['anomaly_map'], padim_res['inspectable_mask'], padim_ms),
                            ('CV_Gradient', cv_res['gradient_residual'], cv_res['inspectable_mask'], None),
                            ('CV_DoG', cv_res['dog_residual'], cv_res['inspectable_mask'], None),
                        )
                        for model, anomaly_map, inspectable_mask, latency in variants:
                            pooled=pool_anomaly_map(anomaly_map, inspectable_mask,
                                                     primary=p_pool,top_k=top_k,top_pct=top_pct)
                            score=pooled['score_primary']
                            if score is None or not np.isfinite(score):
                                raise ValueError(f'{model}: no inspectable pixels or invalid score')
                            threshold=frame_thresholds[model]
                            completed_frame_rows.append({'model':model,'video':doc['rel'],'category':doc['rel'].split('/')[0],
                                            'frame_idx':idx,'timestamp_ms':ann.get('timestamp_ms'),
                                            'label':int(ann['label']),'score':float(score),'pred':int(score>=threshold),
                                            'threshold':threshold,'score_max':pooled['score_max'],
                                            'score_top_pct':pooled['score_top_pct'],'score_top_k':pooled['score_top_k'],
                                            'inspectable_pixels':pooled['valid_pixel_count'],
                                            'mask_coverage':pooled['mask_coverage'],'latency_ms':latency,
                                            'split':summary['split'],'split_match_method':summary['split_match_method'],
                                            'annotation_file':str(doc['json_path']),
                                            'preprocess_matches_phase2': summary['preprocess_matches_phase2']})
                        results.extend(completed_frame_rows)
                        summary['scored']+=1
                    except Exception as e:
                        summary['errors']+=1
                        failures.append({'video':doc['rel'],'frame_idx':idx,'reason':str(e)})
                    needed.remove(idx)
                idx+=1
        finally:
            capture.release()
        intentional_limit = max_frames is not None and processed >= max_frames
        if not intentional_limit:
            for remaining in sorted(needed):
                failures.append({'video':doc['rel'],'frame_idx':remaining,'reason':'video_ended_or_not_decoded'})
                summary['errors']+=1
        if verbose:
            print(f'  {doc["rel"]} [{summary["split"]}]: {summary["scored"]}/{summary["selected"]} scored, {summary["errors"]} errors, {time.perf_counter()-started:.1f}s')
    df=pd.DataFrame(results)
    if not df.empty:
        df=df.sort_values(['model','video','frame_idx'])
    df.to_csv(output/'frame_scores.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(per_video).to_csv(output/'coverage_by_video.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(failures,columns=['video','frame_idx','reason']).to_csv(output/'failed_frames.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(excluded,columns=['video','split','reason','selected_frames']).to_csv(output/'excluded_videos.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(skipped,columns=['video','frame_idx','reason']).to_csv(output/'skipped_review_records.csv',index=False,encoding='utf-8-sig')
    metrics=[]; by_category=[]; by_video=[]
    if not df.empty:
        for name in MODELS:
            m=df[df.model==name]
            metrics.append(metric_row(m,'{}'.format(name),'all_included_descriptive'))
            official=m[m.split.isin(TEST_SPLITS) & (m.preprocess_matches_phase2 == True)]
            metrics.append(metric_row(official,name,'phase2_matched_test_only'))
            unknown=m[m.split.isin(EXPLORATORY_SPLITS) | (m.preprocess_matches_phase2 == False)]
            metrics.append(metric_row(unknown,name,'exploratory_unknown_or_review'))
            for cat,group in m.groupby('category'):
                by_category.append({**metric_row(group,name,'category'), 'category':cat})
            for vid,group in m.groupby('video'):
                by_video.append({**metric_row(group,name,'video'), 'video':vid, 'split':group.split.iloc[0]})
    pd.DataFrame(metrics, columns=['model','subset','n','positive','negative','tn','fp','fn','tp','precision','recall','specificity','f1','accuracy','balanced_accuracy','auroc','auprc']).to_csv(output/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(by_category).to_csv(output/'metrics_by_category.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(by_video).to_csv(output/'metrics_by_video.csv',index=False,encoding='utf-8-sig')
    error_rows=df[df.label!=df.pred].copy() if not df.empty else pd.DataFrame()
    error_rows.to_csv(output/'false_predictions.csv',index=False,encoding='utf-8-sig')
    summary={
        'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'run_id':run_id,'run_dir':str(run_dir),'data_dir':str(data),'annotations_dir':str(annotations),
        'primary_pooling':p_pool,'cue_weights':cue_weights,
        'padim_feature_device':str(padim.device),
        'thresholds':frame_thresholds,
        'cv_ablation_calibration': {'source_split':'val_calibration',
                                    'normal_frames':ablation_calibration_n,
                                    'frame_quantile':float(cal_cfg.get('frame_quantile',0.99))},
        'video_count':len(docs),'video_included':len(plan),
        'selected_total':sum(len(x['selected']) for x in docs.values()),
        'selected_included':sum(v['selected'] for v in per_video if v['included']),
        'frames_scored':sum(v['scored'] for v in per_video),
        'failed_frames':len(failures),'split_counts':dict(Counter(v['split'] for v in per_video)),
        'preprocessing_mismatch_videos':preprocessing_warnings,
        'notes':['PaDiM and CV Reference reuse locked Phase2 thresholds; CV Gradient and CV DoG are calibrated on confirmed normal validation frames only.',
                 'Source video decoded sequentially; ROI JSONL geometry reused for metadata runs; annotation geometry is legacy-only.',
                 'Unverified/exploratory or preprocessing-mismatched videos are not counted as matched test.',
                 'Frame-level metrics are correlated within videos, not independent images.',
                 'CV temporal feature must be disabled to guarantee sparse frame parity.'],
        'output':str(output)}
    atomic_json(output/'summary.json',summary)
    if verbose:
        print('\nWrote Phase 3 results to', output)
        if metrics: print(pd.DataFrame(metrics)[['model','subset','n','f1','auroc','auprc']].to_string(index=False))
    return {'summary':summary,'metrics':pd.DataFrame(metrics),'scores':df,
            'coverage':pd.DataFrame(per_video),'failures':pd.DataFrame(failures),
            'output_dir':output}


def main():
    ap=argparse.ArgumentParser(description='Run Phase3 frame-level inference directly on annotated MOV sources')
    ap.add_argument('--project',type=Path,default=Path(__file__).resolve().parent)
    ap.add_argument('--run-id',default=None)
    ap.add_argument('--config',type=Path,default=None,help='Explicit config, including frozen legacy experiments')
    ap.add_argument('--data-dir',type=Path,default=None)
    ap.add_argument('--annotations-dir',type=Path,default=None)
    ap.add_argument('--output-dir',type=Path,default=None)
    ap.add_argument('--max-frames',type=int,default=None)
    ap.add_argument('--no-unverified',action='store_true')
    ap.add_argument('--include-train-val',action='store_true',help='Exploratory ONLY! Never claim holdout metrics on training/calibration')
    ap.add_argument('--padim-device',choices=('cpu','cuda'),default=None,
                    help='Runtime device for PaDiM feature extraction; does not change experiment config')
    args=ap.parse_args()
    run_benchmark(args.project,args.run_id,args.data_dir,args.annotations_dir,args.output_dir,
                  args.max_frames,include_unverified=not args.no_unverified,
                  include_train_val=args.include_train_val,padim_device=args.padim_device,config_path=args.config)

if __name__=='__main__':main()
