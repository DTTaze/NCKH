"""Versioned source-video ROI reconstruction. Public sizes are (width, height)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import zlib
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from .adapter import PreprocessConfig, create_liquid_masks

SCHEMA = 'source-roi-v1'


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def encode_metadata(result, cfg, video_path, video_id, fps, source_hash=None):
    """Keep scalar diagnostics; encode the exact source binary silhouette, never RGB."""
    excluded = {'raw_pose', 'tracked_pose'}
    meta = {k: v for k, v in result.items()
            if k not in excluded and not isinstance(v, np.ndarray)}
    mask = result['bottle_mask']
    config = asdict(cfg)
    meta.update(schema_version=SCHEMA, video_path=str(Path(video_path).resolve()),
                video_id=video_id, source_sha256=source_hash, source_fps=float(fps),
                source_size=[mask.shape[1], mask.shape[0]], preprocessing=config,
                preprocessing_hash=PreprocessConfig.from_dict(config).config_hash(),
                reference_size=[cfg.canonical_bottle_width, cfg.canonical_bottle_height],
                mask_encoding='zlib-packbits-big-row-major',
                source_mask=base64.b64encode(zlib.compress(np.packbits(mask > 0).tobytes())).decode('ascii'),
                alignment=result.get('rotation_matrix').tolist() if result.get('rotation_matrix') is not None else None)
    meta['tracking'] = result.get('tracked_pose')
    meta['opencv_version'] = cv2.__version__
    return meta


def reconstruct(frame, meta, output_size=None):
    if meta.get('schema_version') != SCHEMA:
        raise ValueError('ROI metadata schema incompatible; re-export Phase 1')
    if not meta.get('quality_ok'):
        raise ValueError(f"ROI quality rejected: {meta.get('quality_reasons')}")
    sw, sh = meta['source_size']
    if frame.shape[:2] != (sh, sw):
        raise ValueError('Source video dimensions do not match ROI metadata')
    rw, rh = meta['reference_size']
    tw, th = output_size or (rw, rh)
    if any(isinstance(v, bool) or int(v) != v or v <= 0 for v in (tw, th)):
        raise ValueError('Output size must contain positive integer width, height')
    tw, th = int(tw), int(th)
    raw = zlib.decompress(base64.b64decode(meta['source_mask'], validate=True))
    if len(raw) != (sw * sh + 7)//8:
        raise ValueError('Invalid encoded source mask length')
    source_mask = np.unpackbits(np.frombuffer(raw, np.uint8), count=sw*sh).reshape(sh,sw)*np.uint8(255)
    matrix = np.asarray(meta['alignment'], dtype=np.float64)
    if matrix.shape != (2,3) or not np.isfinite(matrix).all():
        raise ValueError('Invalid canonical affine geometry')
    cfg = PreprocessConfig.from_dict(meta['preprocessing'])
    if cfg.config_hash() != meta['preprocessing_hash']:
        raise ValueError('Metadata preprocessing hash mismatch')
    bottle = cv2.warpAffine(source_mask, matrix, (rw,rh), flags=cv2.INTER_NEAREST)
    valid, weight, _, _ = create_liquid_masks(bottle, meta['liquid_level_y'], cfg)
    # Freeze original segmentation/exclusion decisions; only image sampling gains detail.
    if (tw,th) != (rw,rh):
        bottle = cv2.resize(bottle, (tw,th), interpolation=cv2.INTER_NEAREST)
        valid = cv2.resize(valid, (tw,th), interpolation=cv2.INTER_NEAREST)
        weight = cv2.resize(weight, (tw,th), interpolation=cv2.INTER_LINEAR)
        weight[valid == 0] = 0
    scaled = matrix * np.array([[tw/rw], [th/rh]])
    canonical = cv2.warpAffine(frame, scaled, (tw,th), flags=cv2.INTER_LINEAR)
    canonical = cv2.bitwise_and(canonical, canonical, mask=bottle)
    image = cv2.bitwise_and(canonical, canonical, mask=valid)
    return dict(image=image, mask=valid, weight=weight, canonical_bottle=canonical,
                bottle_mask=bottle, rotation_matrix=scaled, metadata=meta)


class ROIReader:
    """One reusable decoder per active video, process-local and spawn/pickle safe."""
    def __init__(self):
        self._captures = {}
        self._pid = os.getpid()
        self._metadata = {}
        self._verified = set()

    def frame(self, path, index):
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        path = str(Path(path).resolve())
        if index < 0 or int(index) != index:
            raise ValueError('Frame index must be a nonnegative integer')
        if path not in self._captures:
            self.close()  # bounded handles; sequential same-video samples reuse capture
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                raise FileNotFoundError(f'Cannot open source video: {path}')
            self._captures[path] = (cap, 0)
        cap, next_idx = self._captures[path]
        if next_idx != index:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
                raise RuntimeError(f'Cannot seek frame {index}: {path}')
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f'Cannot decode frame {index}: {path}')
        self._captures[path] = (cap, index+1)
        return frame

    def metadata(self, record, base_dir):
        path = Path(base_dir)/record['roi_metadata_path']
        stat = path.stat()
        key = (str(path.resolve()), stat.st_size, stat.st_mtime_ns, record['roi_metadata_sha256'])
        if key not in self._metadata:
            if file_hash(path) != record['roi_metadata_sha256']:
                raise ValueError('ROI metadata identity mismatch')
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
            self._metadata = {key: {(r['frame_idx'],r['bottle_id']):r for r in rows}}
        meta = self._metadata[key][(record['frame_idx'],record['bottle_id'])]
        if meta['video_id'] != record['video_id'] or meta['preprocessing_hash'] != record['preprocessing_hash']:
            raise ValueError('Manifest/ROI metadata identity mismatch')
        if record.get('source_sha256') and meta['source_sha256'] != record['source_sha256']:
            raise ValueError('Manifest/source identity mismatch')
        return meta

    def get_roi(self, record, base_dir, output_size=None, frame=None):
        meta = self.metadata(record, base_dir)
        path = Path(meta['video_path'])
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns, meta['source_sha256'])
        if key not in self._verified:
            if not meta['source_sha256'] or file_hash(path) != meta['source_sha256']:
                raise ValueError('Source video identity mismatch')
            self._verified.add(key)
        return reconstruct(self.frame(path, meta['frame_idx']) if frame is None else frame, meta, output_size)

    def close(self):
        for cap, _ in self._captures.values():
            cap.release()
        self._captures.clear()

    def __getstate__(self):
        return {}

    def __setstate__(self, state):
        self.__init__()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __del__(self):
        self.close()
