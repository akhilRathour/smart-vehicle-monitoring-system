"""Follows each plate through the video and remembers which vehicle it belongs to."""

from dataclasses import dataclass, field

import numpy as np
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import IterableSimpleNamespace

from detection.plate_detector import Box, Plate
from ocr.plate_format import is_valid
from ocr.plate_reader import Reading
from ocr.voting import vote
from tracking.vehicle_tracker import Track


@dataclass
class PlateTrack:
    id: int
    plate: Plate
    vehicle_id: int | None = None  # None while no detected vehicle has contained this plate
    last_frame: int = 0
    readings: list[Reading] = field(default_factory=list)
    widths: list[int] = field(default_factory=list)  # crop width of each reading, in pixels
    result: Reading | None = None  # the vote over all readings so far
    stable_reads: int = 0  # how many reads in a row the result has stayed the same
    finished: bool = False  # no more reading needed
    next_read: int = 0  # frame number
    crop: np.ndarray | None = None  # the crop of the most confident reading

    def add_reading(self, reading: Reading, crop: np.ndarray, stable_reads_needed: int,
                    stable_confidence: float = 0.0) -> None:
        if not self.readings or reading.confidence > max(r.confidence for r in self.readings):
            self.crop = crop
        self.readings.append(reading)
        self.widths.append(crop.shape[1])
        result = vote(self.readings, self.widths)
        same = self.result is not None and result is not None and result.text == self.result.text
        self.stable_reads = self.stable_reads + 1 if same else 1
        self.result = result
        self.finished = self.stable_reads >= stable_reads_needed and self.valid and result.confidence >= stable_confidence

    @property
    def valid(self) -> bool:
        return self.result is not None and is_valid(self.result.text)

    @property
    def best_confidence(self) -> float:
        return max((r.confidence for r in self.readings), default=0.0)


def find_vehicle(plate: Box, vehicles: list[Track]) -> Track | None:
    """The smallest vehicle box around the plate's centre, since boxes of nearby vehicles overlap."""
    x, y = (plate[0] + plate[2]) / 2, (plate[1] + plate[3]) / 2
    around = [v for v in vehicles if v.box[0] <= x <= v.box[2] and v.box[1] <= y <= v.box[3]]
    return min(around, key=lambda v: (v.box[2] - v.box[0]) * (v.box[3] - v.box[1]), default=None)


class PlateTracker:
    """Use one instance per camera."""

    def __init__(self, lost_seconds: float, min_confidence: float, fps: float):
        self._buffer = max(1, round(lost_seconds * fps))
        self._tracker = BYTETracker(
            IterableSimpleNamespace(
                track_high_thresh=min_confidence,
                new_track_thresh=min_confidence,
                track_low_thresh=min_confidence,
                track_buffer=self._buffer,
                match_thresh=0.8,
                fuse_score=False,
            )
        )
        self._tracks: dict[int, PlateTrack] = {}
        self._frame = 0

    def update(self, plates: list[Plate], vehicles: list[Track], image: np.ndarray) -> list[PlateTrack]:
        self._frame += 1
        rows = []
        for plate in plates:
            x1, y1, x2, y2 = plate.box
            # Plates are so small that they may not overlap their own previous position. A margin fixes that.
            margin = x2 - x1
            rows.append([x1 - margin, y1 - margin, x2 + margin, y2 + margin, plate.confidence, 0])
        boxes = Boxes(np.array(rows, dtype=np.float32).reshape(-1, 6), image.shape[:2])

        current = []
        for row in self._tracker.update(boxes, image):
            track_id, plate = int(row[4]), plates[int(row[7])]
            track = self._tracks.setdefault(track_id, PlateTrack(track_id, plate))
            track.plate = plate
            track.last_frame = self._frame
            # Keep the last known vehicle when its box disappears, e.g. once it is too close to the camera.
            if vehicle := find_vehicle(plate.box, vehicles):
                track.vehicle_id = vehicle.id
            current.append(track)

        self._tracks = {i: t for i, t in self._tracks.items() if self._frame - t.last_frame <= self._buffer + 1}
        return current
