"""Turns vehicles crossing the gate line into ENTRY and EXIT events."""

import math
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from pipeline.config import GateConfig
from pipeline.visits import VisitBook
from tracking.plate_tracker import PlateTrack
from tracking.vehicle_tracker import Track


class Gate:
    """Tells whether a point is inside (building side) or outside, in pixels."""

    def __init__(self, config: GateConfig, width: int, height: int):
        self.anchor = config.anchor
        scale = np.array([width, height], dtype=np.float64)
        self._margin = config.margin * math.hypot(width, height)
        if config.line is not None:
            self._start, end = (np.array(p) * scale for p in config.line)
            self._direction = (end - self._start) / np.linalg.norm(end - self._start)
            self._inside_sign = np.sign(self._signed_distance(np.array(config.inside) * scale))
            if self._inside_sign == 0:
                raise ValueError("gate.inside lies on the gate line")
            self._polygon = None
        else:
            self._polygon = (np.array(config.polygon) * scale).astype(np.float32)

    def _signed_distance(self, point: np.ndarray) -> float:
        offset = point - self._start
        return float(self._direction[0] * offset[1] - self._direction[1] * offset[0])

    def side(self, x: float, y: float) -> bool | None:
        """True inside, False outside, None within the margin, where the side is not trusted."""
        if self._polygon is not None:
            distance = cv2.pointPolygonTest(self._polygon, (float(x), float(y)), True)
        else:
            distance = self._signed_distance(np.array([x, y])) * self._inside_sign
        if abs(distance) <= self._margin:
            return None
        return bool(distance > 0)


@dataclass
class _Crossing:
    direction: str  # ENTRY or EXIT
    timestamp: float
    vehicle_crop: np.ndarray | None


@dataclass
class _Subject:
    """Something that can cross the gate: a vehicle, or a plate whose vehicle is never detected."""

    side: bool | None = None
    last_frame: int = 0
    vehicle_type: str | None = None
    crossings: list[_Crossing] = field(default_factory=list)


class GateEvents:
    """Use one instance per camera.

    A crossing becomes an event once the vehicle's plate is settled: when its reading is stable,
    or when both the vehicle and its plates have left the frame.
    """

    def __init__(self, gate: Gate, camera_id: str, lost_frames: int, min_confidence: float,
                 snapshot_dir: Path, visits: VisitBook | None = None):
        self._gate = gate
        self._camera = camera_id
        self._lost = lost_frames
        self._min_confidence = min_confidence
        self._snapshots = snapshot_dir
        self._subjects: dict[tuple[str, int], _Subject] = {}
        self._plates: dict[int, PlateTrack] = {}
        self._used_plates: set[tuple[int, str]] = set()  # (plate track, direction) already in an event
        self.visits = visits or VisitBook()
        self._frame = 0

    def update(self, frame: int, timestamp: float, image: np.ndarray,
               vehicles: list[Track], plates: list[PlateTrack]) -> list[dict]:
        self._frame = frame
        for plate in plates:
            self._plates[plate.id] = plate
        for vehicle in vehicles:
            x1, y1, x2, y2 = vehicle.box
            y = y2 if self._gate.anchor == "bottom" else (y1 + y2) / 2
            self._see(("vehicle", vehicle.id), (x1 + x2) / 2, y, timestamp, image, vehicle.box,
                      vehicle.vehicle_type)
        for plate in plates:
            if plate.vehicle_id is None:  # the vehicle is cut off or not detected: follow the plate
                x1, y1, x2, y2 = plate.plate.box
                self._see(("plate", plate.id), (x1 + x2) / 2, (y1 + y2) / 2, timestamp, image, None, None)
        return self._emit_ready(final=False)

    def close(self) -> list[dict]:
        """Emit whatever is still waiting, e.g. at the end of a video."""
        return self._emit_ready(final=True)

    def _see(self, key, x, y, timestamp, image, box, vehicle_type) -> None:
        subject = self._subjects.setdefault(key, _Subject())
        subject.last_frame = self._frame
        subject.vehicle_type = vehicle_type or subject.vehicle_type
        side = self._gate.side(x, y)
        if side is None:
            return
        if subject.side is not None and side != subject.side:
            crop = image[max(0, box[1]) : box[3], max(0, box[0]) : box[2]].copy() if box else None
            subject.crossings.append(_Crossing("ENTRY" if side else "EXIT", timestamp, crop))
        subject.side = side

    def _gone(self, last_frame: int) -> bool:
        return self._frame - last_frame > self._lost

    def _usable(self, plate: PlateTrack) -> bool:
        """A plate's reading counts if it is confident enough and a valid format."""
        return plate.valid and plate.best_confidence >= self._min_confidence

    def _emit_ready(self, final: bool) -> list[dict]:
        events = []
        for key, subject in list(self._subjects.items()):
            kind, track_id = key
            linked = [self._plates[track_id]] if kind == "plate" else [
                p for p in self._plates.values() if p.vehicle_id == track_id
            ]
            usable = [p for p in linked if self._usable(p)]
            settled = any(p.finished for p in usable) or (
                self._gone(subject.last_frame) and all(self._gone(p.last_frame) for p in linked)
            )
            if subject.crossings and (settled or final):
                plate = max(usable, key=lambda p: p.result.confidence, default=None)
                for crossing in subject.crossings:
                    if kind == "plate" and plate is None:
                        continue  # a plate track with no valid reading is not evidence of a vehicle
                    if any((p.id, crossing.direction) in self._used_plates for p in linked):
                        continue  # the same vehicle already crossed here as an undetected vehicle
                    events.append(self._event(crossing, subject, kind, track_id, plate))
                    self._used_plates.update((p.id, crossing.direction) for p in linked)
                subject.crossings.clear()
            if self._gone(subject.last_frame) and not subject.crossings:
                del self._subjects[key]
        # Keep a plate that has left the frame while its vehicle is still around: the vehicle may cross later.
        for plate_id, plate in list(self._plates.items()):
            needed = ("vehicle", plate.vehicle_id) in self._subjects or ("plate", plate_id) in self._subjects
            if self._gone(plate.last_frame) and not needed:
                del self._plates[plate_id]
        return events

    def _event(self, crossing: _Crossing, subject: _Subject, kind: str, track_id: int,
               plate: PlateTrack | None) -> dict:
        text = plate.result.text if plate else None
        event_id = str(uuid.uuid4())
        visit = None
        if text and crossing.direction == "ENTRY":
            self.visits.enter(event_id, text, crossing.timestamp)
        elif text:
            visit = self.visits.leave(text, crossing.timestamp)

        when = datetime.fromtimestamp(crossing.timestamp)
        name = f"{when:%H%M%S_%f}_{kind}{track_id}"
        folder = self._snapshots / self._camera / f"{when:%Y-%m-%d}"
        snapshots = {"plate": plate.crop if plate else None, "vehicle": crossing.vehicle_crop}
        paths = {}
        for part, image in snapshots.items():
            paths[part] = None
            if image is not None and image.size:
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"{name}_{part}.jpg"
                cv2.imwrite(str(path), image)
                paths[part] = path.relative_to(self._snapshots).as_posix()  # relative to the snapshot folder

        return {
            "event_id": event_id,
            "plate": text,
            "confidence": round(plate.result.confidence, 3) if plate else None,
            "vehicle_type": subject.vehicle_type,
            "direction": crossing.direction,
            "timestamp": when.isoformat(timespec="milliseconds"),
            "entry_event_id": visit.entry_event_id if visit else None,
            "dwell_seconds": visit.dwell_seconds if visit else None,
            "fuzzy_match": visit.fuzzy_match if visit else False,
            "camera_id": self._camera,
            "track_id": track_id if kind == "vehicle" else None,
            "plate_track_id": plate.id if plate else None,
            "plate_snapshot": paths["plate"],
            "vehicle_snapshot": paths["vehicle"],
        }
