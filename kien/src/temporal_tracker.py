"""
Temporal Consistency & Anomaly Tracking Module.
Implements Stage 5 from docs/implementation_plan.md.
Tracks defect bounding boxes across consecutive frames using IoU to eliminate
single-frame noise (glare, air bubbles, sensor blips).
"""

from typing import List, Dict, Optional, Tuple, Any


def compute_box_iou(box_a: List[int], box_b: List[int]) -> float:
    """Compute Intersection-over-Union (IoU) between two [x1, y1, x2, y2] boxes."""
    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])

    inter_w = max(0, x_b - x_a)
    inter_h = max(0, y_b - y_a)
    inter_area = inter_w * inter_h

    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    union_area = area_a + area_b - inter_area

    return float(inter_area / union_area)


def compute_center_distance(box_a: List[int], box_b: List[int]) -> float:
    """Compute Euclidean distance between centers of two boxes."""
    c_ax = (box_a[0] + box_a[2]) / 2.0
    c_ay = (box_a[1] + box_a[3]) / 2.0
    c_bx = (box_b[0] + box_b[2]) / 2.0
    c_by = (box_b[1] + box_b[3]) / 2.0
    return float(((c_ax - c_bx) ** 2 + (c_ay - c_by) ** 2) ** 0.5)


class AnomalyTrack:
    """Represents a single persistent anomaly candidate across time."""

    def __init__(self, track_id: int, bbox: List[int], confidence: float, area: float):
        self.track_id = track_id
        self.bbox = bbox  # [x1, y1, x2, y2] in aligned space
        self.confidence = confidence
        self.area = area
        self.hits = 1
        self.consecutive_hits = 1
        self.misses = 0

    def update(self, bbox: List[int], confidence: float, area: float):
        # Smooth box coordinates
        alpha = 0.6
        self.bbox = [
            int(round(alpha * nb + (1 - alpha) * ob))
            for nb, ob in zip(bbox, self.bbox)
        ]
        self.confidence = max(self.confidence, confidence)
        self.area = area
        self.hits += 1
        self.consecutive_hits += 1
        self.misses = 0

    def mark_missed(self):
        self.misses += 1
        self.consecutive_hits = 0


class TemporalAnomalyTracker:
    """
    Manages active anomaly tracks across video frames.
    Enforces that a defect must persist for >= min_consecutive_frames
    before confirming is_foreign_object = True.
    """

    def __init__(
        self,
        min_consecutive_frames: int = 3,
        iou_threshold: float = 0.15,
        max_center_distance: float = 40.0,
        max_missed_frames: int = 2,
    ):
        self.min_consecutive_frames = min_consecutive_frames
        self.iou_threshold = iou_threshold
        self.max_center_distance = max_center_distance
        self.max_missed_frames = max_missed_frames

        self.next_track_id = 1
        self.tracks: List[AnomalyTrack] = []

    def reset(self):
        """Reset all tracks when switching bottles or encountering long gap."""
        self.tracks.clear()
        self.next_track_id = 1

    def update(self, detections: List[Dict[str, Any]]) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        Update tracker with current frame detections in aligned space.
        Returns:
            is_foreign_object: bool
            confirmed_defect: dict with 'bbox', 'confidence', 'hits' or None
        """
        if not detections:
            for track in self.tracks:
                track.mark_missed()
            # Prune dead tracks
            self.tracks = [t for t in self.tracks if t.misses <= self.max_missed_frames]
            return self._get_status()

        # Match detections to existing tracks
        matched_tracks = set()
        matched_dets = set()

        for det_idx, det in enumerate(detections):
            det_box = det["bbox"]
            best_match = None
            best_score = 0.0

            for track_idx, track in enumerate(self.tracks):
                if track_idx in matched_tracks:
                    continue

                iou = compute_box_iou(det_box, track.bbox)
                dist = compute_center_distance(det_box, track.bbox)

                # Match if IoU >= threshold or center distance is very close
                if iou >= self.iou_threshold or dist <= self.max_center_distance:
                    score = iou + max(0.0, (self.max_center_distance - dist) / self.max_center_distance)
                    if score > best_score:
                        best_score = score
                        best_match = track_idx

            if best_match is not None:
                self.tracks[best_match].update(det_box, det["confidence"], det["area"])
                matched_tracks.add(best_match)
                matched_dets.add(det_idx)

        # Mark unmatched tracks as missed
        for track_idx, track in enumerate(self.tracks):
            if track_idx not in matched_tracks:
                track.mark_missed()

        # Add new tracks for unmatched detections
        for det_idx, det in enumerate(detections):
            if det_idx not in matched_dets:
                new_track = AnomalyTrack(
                    track_id=self.next_track_id,
                    bbox=det["bbox"],
                    confidence=det["confidence"],
                    area=det["area"],
                )
                self.next_track_id += 1
                self.tracks.append(new_track)

        # Prune expired tracks
        self.tracks = [t for t in self.tracks if t.misses <= self.max_missed_frames]

        return self._get_status()

    def _get_status(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Find the best confirmed track meeting minimum frame persistence."""
        confirmed_candidates = [
            t for t in self.tracks if t.hits >= self.min_consecutive_frames and t.misses == 0
        ]

        if not confirmed_candidates:
            # Check if any track had hits >= min_consecutive_frames and misses <= 1 (temporary flicker)
            confirmed_candidates = [
                t for t in self.tracks if t.hits >= self.min_consecutive_frames and t.misses <= 1
            ]

        if not confirmed_candidates:
            return False, None

        # Pick the track with highest confidence
        best = max(confirmed_candidates, key=lambda t: (t.hits, t.confidence))
        return True, {
            "bbox": best.bbox,
            "confidence": best.confidence,
            "hits": best.hits,
            "track_id": best.track_id,
        }
