"""Gives each vehicle one ID for as long as it stays in view."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from detection.vehicle_detector import Detection
from pipeline.config import TrackerConfig


@dataclass
class Track:
    id: int
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    confidence: float = 0.0
    last_frame: int = 0
    type_votes: Counter = field(default_factory=Counter)

    @property
    def vehicle_type(self) -> str:
        """The type seen most over the whole track, weighted by confidence."""
        return self.type_votes.most_common(1)[0][0]


class VehicleTracker:
    """Use one instance per camera. The detector can be shared between cameras."""

    def __init__(self, config: TrackerConfig, new_track_confidence: float, fps: float):
        self._buffer = max(1, round(config.lost_seconds * fps))
        settings = IterableSimpleNamespace(
            track_high_thresh=new_track_confidence,
            new_track_thresh=new_track_confidence,
            track_low_thresh=config.low_confidence,
            track_buffer=self._buffer,
            match_thresh=0.8,
            fuse_score=True,
            gmc_method="sparseOptFlow",  # BoT-SORT only: compensates for camera movement
            proximity_thresh=0.5,
            appearance_thresh=0.8,
            with_reid=False,
        )
        self._tracker = {"bytetrack": BYTETracker, "botsort": BOTSORT}[config.type](settings)
        self._tracks: dict[int, Track] = {}
        self._frame = 0

    def update(self, detections: list[Detection], image: np.ndarray) -> list[Track]:
        """Match this frame's detections to known vehicles and return those in view."""
        self._frame += 1
        # Class IDs are not used for matching, so a vehicle keeps its ID if its type flickers.
        rows = [[*d.box, d.confidence, 0] for d in detections]
        boxes = Boxes(np.array(rows, dtype=np.float32).reshape(-1, 6), image.shape[:2])

        current = []
        for row in self._tracker.update(boxes, image):
            track_id, detection = int(row[4]), detections[int(row[7])]
            track = self._tracks.setdefault(track_id, Track(track_id))
            track.box = detection.box
            track.confidence = detection.confidence
            track.last_frame = self._frame
            track.type_votes[detection.vehicle_type] += detection.confidence
            current.append(track)

        # Forget vehicles the tracker can no longer recover, or memory would grow forever.
        self._tracks = {i: t for i, t in self._tracks.items() if self._frame - t.last_frame <= self._buffer + 1}
        return current
