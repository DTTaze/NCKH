import json

import cv2
import numpy as np
import pandas as pd
import pytest

from frame_model_comparison import analyse, load_paired_test
from phase3_frame_benchmark import MODELS, calibrate_cv_ablations


def test_cv_ablation_thresholds_use_only_normal_validation(tmp_path):
    dataset = tmp_path / 'dataset'
    dataset.mkdir()
    records = []
    for i, (split, label, value) in enumerate([
        ('val_calibration', 'normal', 2),
        ('val_calibration', 'normal', 4),
        ('test_anomaly', 'anomaly', 250),
    ]):
        roi = dataset / f'roi_{i}.png'
        mask = dataset / f'mask_{i}.png'
        cv2.imwrite(str(roi), np.full((8, 8, 3), value, dtype=np.uint8))
        cv2.imwrite(str(mask), np.full((8, 8), 255, dtype=np.uint8))
        records.append({'sample_id': str(i), 'split': split, 'label': label,
                        'label_status': 'confirmed', 'roi_path': roi.name,
                        'valid_mask_path': mask.name})
    (dataset / 'manifest.jsonl').write_text(
        '\n'.join(json.dumps(record) for record in records), encoding='utf-8')

    class FakeCV:
        def reset_temporal_state(self):
            pass

        def predict(self, image, mask):
            value = float(image[0, 0, 0])
            return {'gradient_residual': np.full((8, 8), value, dtype=np.float32),
                    'dog_residual': np.full((8, 8), value * 2, dtype=np.float32),
                    'inspectable_mask': mask}

    thresholds, n = calibrate_cv_ablations(tmp_path, FakeCV(), 'max', 50, .01, .5)
    assert n == 2
    assert thresholds == {'CV_Gradient': 3.0, 'CV_DoG': 6.0}


def test_comparison_requires_paired_complete_test_and_bootstraps_videos(tmp_path):
    rows = []
    for video, labels in [('normal.mov', [0, 0]), ('anomaly.mov', [1, 0])]:
        for idx, label in enumerate(labels):
            for model in MODELS:
                rows.append({'model': model, 'video': video, 'frame_idx': idx,
                             'label': label, 'score': .9 if label else .1,
                             'pred': label, 'split': 'test_anomaly' if video == 'anomaly.mov' else 'test_normal',
                             'split_match_method': 'full_path',
                             'preprocess_matches_phase2': True, 'category': 'example',
                             'threshold': .5})
    pd.DataFrame(rows).to_csv(tmp_path / 'frame_scores.csv', index=False)
    pd.DataFrame([
        {'video': 'normal.mov', 'split': 'test_normal', 'split_match_method': 'full_path',
         'preprocess_matches_phase2': True, 'selected': 2, 'scored': 2},
        {'video': 'anomaly.mov', 'split': 'test_anomaly', 'split_match_method': 'full_path',
         'preprocess_matches_phase2': True, 'selected': 2, 'scored': 2},
    ]).to_csv(tmp_path / 'coverage_by_video.csv', index=False)
    tables = analyse(tmp_path, bootstrap_replicates=100, seed=1)
    assert set(tables['frame_metrics'].model) == set(MODELS)
    assert (tables['frame_metrics'].n_frames == 4).all()
    assert (tables['frame_metrics'].f1 == 1).all()
    assert (tables['paired_differences'].estimate.fillna(0) == 0).all()
    assert (tmp_path / 'comparison_protocol.json').is_file()

    incomplete = pd.read_csv(tmp_path / 'coverage_by_video.csv')
    incomplete.loc[0, 'scored'] = 1
    incomplete.to_csv(tmp_path / 'coverage_by_video.csv', index=False)
    with pytest.raises(ValueError, match='Incomplete held-out'):
        load_paired_test(tmp_path)
