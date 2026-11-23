import json
import cv2
import numpy as np
import pytest

from src.phase1.adapter import PreprocessConfig, align_canonical, create_liquid_masks
from src.phase1.roi import encode_metadata, reconstruct, ROIReader


def test_benchmark_loads_metadata_and_legacy_roi_pairs(tmp_path):
    from src.phase1.adapter import write_image
    from src.phase1.roi import file_hash
    from src.benchmark.data import _load_roi_pairs

    cfg, frame, result, _, _ = fixture()
    video = tmp_path / 'frames.avi'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 25, (400, 600))
    for _ in range(3):
        writer.write(frame)
    writer.release()
    metadata = encode_metadata(result, cfg, video, 'vid', 25, file_hash(video))
    metadata_path = tmp_path / 'frames.jsonl'
    metadata_path.write_text(json.dumps(metadata) + '\n', encoding='utf-8')
    record = dict(sample_id='sample', video_id='vid', frame_idx=2, bottle_id=1,
                  preprocessing_hash=metadata['preprocessing_hash'],
                  roi_metadata_path=metadata_path.name,
                  roi_metadata_sha256=file_hash(metadata_path))
    images, masks = _load_roi_pairs([record], tmp_path, (512, 256), 'Train')
    assert images[0].shape == (512, 256, 3)
    assert masks[0].shape == (512, 256)

    write_image(tmp_path / 'roi.png', images[0])
    write_image(tmp_path / 'mask.png', masks[0])
    legacy = dict(sample_id='legacy', roi_path='roi.png', valid_mask_path='mask.png')
    legacy_images, legacy_masks = _load_roi_pairs([legacy], tmp_path, (512, 256), 'Train')
    np.testing.assert_array_equal(legacy_images[0], images[0])
    np.testing.assert_array_equal(legacy_masks[0], masks[0])

    from src.benchmark.data import iter_video_reconstructed_rois
    doc = dict(cfg=cfg, source=video, rel='normal/frames.avi',
               selected={2: dict(label=0)}, metadata_records={2: record},
               metadata_dataset_dir=tmp_path)
    frame_idx, _, roi, valid, error = next(iter_video_reconstructed_rois(doc, (512, 256)))
    assert frame_idx == 2 and error is None
    np.testing.assert_array_equal(roi, images[0])
    np.testing.assert_array_equal(valid, masks[0])


def fixture():
    cfg = PreprocessConfig()
    rng = np.random.default_rng(12)
    frame = rng.integers(0, 256, (600, 400, 3), dtype=np.uint8)
    mask = np.zeros(frame.shape[:2], np.uint8)
    cv2.ellipse(mask, (200, 300), (70, 220), 13, 0, 360, 255, -1)
    pose = dict(center=[200, 300], width=140, height=440, angle=13)
    aligned = align_canonical(frame, mask, pose, cfg)
    valid, weight, _, _ = create_liquid_masks(aligned['canonical_bottle_mask'], 120, cfg)
    result = dict(aligned, frame_idx=2, timestamp_ms=80., bottle_id=1,
                  quality_ok=True, quality_reasons=[], bottle_mask=mask,
                  liquid_level_y=120, tracked_pose=pose)
    return cfg, frame, result, valid, weight


def test_exact_legacy_and_resolutions():
    cfg, frame, result, valid, weight = fixture()
    meta = json.loads(json.dumps(encode_metadata(result, cfg, 'test.avi', 'vid', 25)))
    for size in [(256,512), (512,1024), (128,256)]:
        out = reconstruct(frame, meta, size)
        assert out['image'].shape == (size[1], size[0], 3)
        assert set(np.unique(out['mask'])) <= {0,255}
        assert np.all(out['weight'][out['mask']==0] == 0)
        np.testing.assert_allclose(out['rotation_matrix'], result['rotation_matrix'] * np.array([[size[0]/256],[size[1]/512]]))
    out = reconstruct(frame, meta, (256,512))
    np.testing.assert_array_equal(out['mask'], valid)
    np.testing.assert_array_equal(out['weight'], weight)
    np.testing.assert_array_equal(out['image'], cv2.bitwise_and(result['canonical_bottle'], result['canonical_bottle'], mask=valid))
    meta['quality_ok'] = False
    with pytest.raises(ValueError, match='quality'):
        reconstruct(frame, meta, (256,512))


def test_reader_seek_and_pickle(tmp_path):
    import pickle
    path = tmp_path/'frames.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25, (40,60))
    for i in range(5):
        writer.write(np.full((60,40,3), i*40, np.uint8))
    writer.release()
    with ROIReader() as reader:
        for i in [0,1,4,2]:
            assert abs(reader.frame(path,i).mean()-i*40) < 2
        clone = pickle.loads(pickle.dumps(reader))
        assert not clone._captures
        clone.close()


def test_padding_coordinates_and_corrupt_contract():
    cfg, frame, result, _, _ = fixture()
    meta = encode_metadata(result, cfg, 'test.avi', 'vid', 25)
    # A far-outside source crop must pad with zero and contain no valid pixels.
    meta['alignment'][0][2] += 2000
    sample = reconstruct(frame, meta, (256,512))
    assert not sample['image'].any() and not sample['mask'].any()
    meta['schema_version'] = 'unknown'
    with pytest.raises(ValueError, match='schema'):
        reconstruct(frame, meta)
    meta['schema_version'] = 'source-roi-v1'
    meta['preprocessing']['bottom_exclusion_ratio'] = .5
    with pytest.raises(ValueError, match='hash'):
        reconstruct(frame, meta)


def test_export_defaults_quality_and_partial_reuse(tmp_path, monkeypatch):
    import scripts.phase2.export as exporter
    from src.phase1.adapter import safe_video_stem
    cfg, frame, result, _, _ = fixture()
    video = tmp_path/'normal'/'clip.avi'
    video.parent.mkdir()
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'MJPG'), 25, (400,600))
    for _ in range(3):
        writer.write(frame)
    writer.release()

    class Pipeline:
        def __init__(self, *args):
            pass
        def process(self, frame, idx, fps):
            return dict(result, frame_idx=idx, quality_ok=idx != 1,
                        quality_reasons=['bottle_clipped'] if idx == 1 else [])

    monkeypatch.setattr(exporter, 'PreprocessingPipeline', Pipeline)
    meta_dir = tmp_path/'metadata'
    accepted, count = exporter.process_and_export_video(video, tmp_path, tmp_path/'png', meta_dir, cfg, max_frames=2)
    assert (accepted,count) == (1,2)
    assert not list(tmp_path.rglob('*.png')) and not list(tmp_path.rglob('*.npz'))
    rows = [json.loads(line) for line in (meta_dir/f'{safe_video_stem(video,tmp_path)}_frames.jsonl').read_text().splitlines()]
    assert rows[1]['quality_reasons'] == ['bottle_clipped']
    with pytest.raises(ValueError, match='partial'):
        exporter.process_and_export_video(video, tmp_path, tmp_path/'png', meta_dir, cfg)
    assert exporter.process_and_export_video(video, tmp_path, tmp_path/'png', meta_dir, cfg, max_frames=2) == (1,2)


def test_metadata_pipeline_end_to_end(tmp_path, monkeypatch):
    """Actual small CV/PaDiM fit, calibration, evaluation and labelled benchmark."""
    import yaml
    from src.phase1.adapter import compute_video_id
    from src.phase1.roi import file_hash
    from scripts.phase2.split import run_split
    from scripts.phase2.fit_cv import run_fit_cv
    from scripts.phase2.fit_padim import run_fit_padim
    from scripts.phase2.calibrate import run_calibrate
    from scripts.phase2.evaluate import run_evaluate
    from src.phase2.dataset import CanonicalLiquidDataset
    from src.phase2.manifest import load_manifest_jsonl
    from phase3_frame_benchmark import run_benchmark

    monkeypatch.chdir(tmp_path)
    cfg, frame, result, _, _ = fixture()
    source = tmp_path/'data'
    run = tmp_path/'output'/'smoke'
    metadata_dir = run/'dataset'/'metadata'
    metadata_dir.mkdir(parents=True)
    annotations = tmp_path/'annotations'
    annotations.mkdir()
    for v in range(4):
        category = 'normal' if v < 3 else 'anomaly'
        path = source/category/f'{v}.avi'
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25, (400,600))
        for i in range(4):
            writer.write(np.uint8(np.clip(frame.astype(float)*(.8+v*.03)+i,0,255)))
        writer.release()
        rows = []
        for i in range(4):
            row = encode_metadata(dict(result, frame_idx=i, timestamp_ms=i*40), cfg, path, compute_video_id(path,source), 25, file_hash(path))
            row.update(video=path.relative_to(source).as_posix(), category=category)
            rows.append(row)
        (metadata_dir/f'{v}_frames.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
        (annotations/f'{v}.json').write_text(json.dumps(dict(
            source_video=dict(relative_path=path.relative_to(source).as_posix()),
            preprocess_config=cfg.to_dict(), frames=[dict(frame_idx=0, selected=True, label=int(v==3))]
        )), encoding='utf-8')
    config = dict(run_id='smoke', dataset=dict(backend='metadata'),
        paths=dict(dataset_dir=str(source), output_base_dir=str(tmp_path/'output')),
        preprocessing=cfg.to_dict(),
        cv=dict(img_size=[128,64], min_train_support_count=1),
        padim=dict(img_size=[64,32], d_dim=3, batch_size=2, device='cpu', min_patch_support_ratio=.25),
        split=dict(normal_train_count=1,normal_val_count=1,normal_test_count=1,
                   train_sampling=dict(min_time_delta_ms=0, max_frames_per_video=4)),
        label_roles={k:dict(label=k,status='confirmed') for k in ('normal','anomaly')})
    config_dir = tmp_path/'configs'
    config_dir.mkdir()
    config_path = config_dir/'phase2_baselines.yaml'
    config_path.write_text(yaml.safe_dump(config),encoding='utf-8')
    run_split(config_path)
    records = load_manifest_jsonl(run/'dataset'/'manifest.jsonl')
    dataset = CanonicalLiquidDataset(records, run/'dataset', img_size=(128,64), use_weight=True)
    assert dataset[0]['image'].shape == (128,64,3)
    assert dataset[0]['weight'].shape == (128,64)
    run_fit_cv(config_path)
    run_fit_padim(config_path)
    run_calibrate(config_path)
    run_evaluate(config_path)
    outcome = run_benchmark(tmp_path, data_dir=source, annotations_dir=annotations,
                            output_dir=tmp_path/'benchmark', verbose=False)
    assert outcome['summary']['frames_scored'] == 2
    assert outcome['summary']['failed_frames'] == 0
    # DataLoader's Windows spawn path must reopen its own video handles.
    from torch.utils.data import DataLoader
    from src.phase2.dataset import collate_canonical_batch
    worker_batch = next(iter(DataLoader(dataset, batch_size=1, num_workers=1, collate_fn=collate_canonical_batch)))
    np.testing.assert_array_equal(worker_batch['image'][0], dataset[0]['image'])
    # Changed content must fail, even while the reader has cached the metadata.
    rec = records[0]
    path = run/'dataset'/rec['roi_metadata_path']
    path.write_text(path.read_text(encoding='utf-8')+'\n',encoding='utf-8')
    with pytest.raises(ValueError, match='identity'):
        dataset[0]
    config['cv']['img_size'] = [256,128]
    config_path.write_text(yaml.safe_dump(config),encoding='utf-8')
    with pytest.raises(ValueError, match='hash mismatch'):
        run_fit_cv(config_path)
