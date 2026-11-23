"""Small real-video reconstruction audit; never writes into existing runs."""
import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.phase1.adapter import PreprocessConfig, PreprocessingPipeline, compute_video_id, safe_video_stem, read_image
from src.phase1.roi import ROIReader, file_hash
from scripts.phase2.export import process_and_export_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=Path('configs/phase2_baselines.yaml'))
    parser.add_argument('--max-frames', type=int, default=60)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding='utf-8'))
    cfg = PreprocessConfig.from_dict(config['preprocessing'])
    source = Path(config['paths']['dataset_dir']).resolve()
    video = args.video.resolve()
    report = dict(video=video.relative_to(source).as_posix(), comparisons=[])
    with tempfile.TemporaryDirectory(prefix='nckh_roi_validation_') as temporary:
        base = Path(temporary)
        accepted, total = process_and_export_video(video, source, base/'png', base/'metadata', cfg, max_frames=args.max_frames)
        assert not list(base.rglob('*.png')) and not list(base.rglob('*.npz'))
        report.update(accepted=accepted, processed=total)
        metadata_path = base/'metadata'/f'{safe_video_stem(video, source)}_frames.jsonl'
        digest = file_hash(metadata_path)
        records = [json.loads(line) for line in metadata_path.read_text(encoding='utf-8').splitlines()]
        targets = {r['frame_idx']:r for r in records if r['quality_ok']}
        if not targets:
            raise RuntimeError('No accepted frames in this prefix; increase --max-frames or select another video')
        cap = cv2.VideoCapture(str(video))
        pipeline = PreprocessingPipeline(video, cfg)
        fps = cap.get(cv2.CAP_PROP_FPS)
        try:
            with ROIReader() as reader:
                for idx in range(max(targets)+1):
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError('Unexpected decode failure')
                    legacy = pipeline.process(frame, idx, fps)
                    if idx not in targets:
                        continue
                    row = targets[idx]
                    record = dict(frame_idx=idx, bottle_id=row['bottle_id'], video_id=compute_video_id(video,source),
                        preprocessing_hash=cfg.config_hash(), roi_metadata_path=metadata_path.relative_to(base).as_posix(), roi_metadata_sha256=digest)
                    for size in [(256,512),(512,1024),(128,256)]:
                        sample = reader.get_roi(record, base, size)
                        assert sample['image'].shape == (size[1],size[0],3)
                        assert np.all(sample['weight'][sample['mask']==0] == 0)
                        if size == (cfg.canonical_bottle_width,cfg.canonical_bottle_height):
                            difference = np.abs(sample['image'].astype(float)-legacy['liquid_roi'])
                            metrics = dict(frame_idx=idx, image_mae=float(difference.mean()), image_max_error=float(difference.max()),
                                mask_iou=float(np.count_nonzero((sample['mask']>0)&(legacy['liquid_valid_mask']>0))/np.count_nonzero((sample['mask']>0)|(legacy['liquid_valid_mask']>0))),
                                weight_max_error=float(np.max(np.abs(sample['weight']-legacy['liquid_weight_mask']))))
                            assert metrics['image_max_error'] == 0 and metrics['mask_iou'] == 1 and metrics['weight_max_error'] == 0
                            report['comparisons'].append(metrics)
                            old_path = Path(config['paths']['phase1_output_dir'])/'canonical_liquid_roi'/video.relative_to(source).parent/video.stem/f"bottle_{row['bottle_id']:04d}"/f'frame_{idx:06d}.png'
                            if old_path.is_file():
                                old = read_image(old_path)
                                saved_difference = np.abs(sample['image'].astype(float)-old)
                                metrics['saved_png_mae'] = float(saved_difference.mean())
                                metrics['saved_png_max_error'] = float(saved_difference.max())
                                if metrics['saved_png_max_error'] != 0:
                                    raise AssertionError(f'Existing PNG differs; investigate source/config/algorithm identity: {old_path}')
                    if len(report['comparisons']) >= 3:
                        break
        finally:
            cap.release()
        report['metadata_bytes_per_frame'] = metadata_path.stat().st_size/len(records)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    print(serialized)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized+'\n',encoding='utf-8')


if __name__ == '__main__':
    main()
