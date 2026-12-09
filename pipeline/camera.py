"""Everything that happens to one camera's frames: detection, tracking, reading and gate events."""

import time
from dataclasses import dataclass, field

from detection.plate_detector import PlateDetector, crop_plate
from detection.vehicle_detector import VehicleDetector
from ocr.plate_reader import PlateReader
from pipeline.config import Config, resolve_path
from pipeline.gate import Gate, GateEvents
from pipeline.video_source import Frame
from pipeline.visits import OpenVisit, VisitBook
from tracking.plate_tracker import PlateTrack, PlateTracker
from tracking.vehicle_tracker import Track, VehicleTracker


class Models:
    """Loaded once and shared by all cameras."""

    def __init__(self, config: Config):
        self.vehicles = VehicleDetector(config.detector, min_confidence=config.tracker.low_confidence)
        self.device = self.vehicles.device
        self.plates = PlateDetector(config.plate_detector, self.device) if config.plate_detector else None
        self.reader = PlateReader(config.plate_reader, self.device) if self.plates and config.plate_reader else None


@dataclass
class Result:
    vehicles: list[Track]
    plates: list[PlateTrack]
    events: list[dict]


@dataclass
class StageTimes:
    seconds: dict[str, float] = field(
        default_factory=lambda: dict.fromkeys(("vehicles", "tracking", "plates", "reading", "events"), 0.0)
    )


class Camera:
    def __init__(self, name: str, config: Config, models: Models, fps: float,
                 open_visits: list[OpenVisit] | None = None):
        """open_visits: vehicles still inside from earlier runs, so their exit gets a dwell time."""
        self.name = name
        self._config = config
        self._camera = config.cameras[name]
        self._models = models
        self._fps = fps
        self._vehicles = VehicleTracker(config.tracker, config.detector.confidence, fps)
        self._plates = PlateTracker(config.tracker.lost_seconds, config.plate_detector.confidence, fps) if models.plates else None
        self._visits = VisitBook(config.events.fuzzy_max_distance)
        self._visits.load(open_visits or [])
        self._events: GateEvents | None = None  # created at the first frame, when the frame size is known
        self.times = StageTimes()

    def process(self, frame: Frame) -> Result:
        times, started = self.times.seconds, time.perf_counter()
        height, width = frame.image.shape[:2]
        for x1, y1, x2, y2 in self._camera.mask:
            frame.image[int(y1 * height) : int(y2 * height), int(x1 * width) : int(x2 * width)] = 0

        def lap(stage: str) -> None:
            nonlocal started
            now = time.perf_counter()
            times[stage] += now - started
            started = now

        detections = self._models.vehicles.detect(frame.image)
        lap("vehicles")
        vehicles = self._vehicles.update(detections, frame.image)
        lap("tracking")
        plates: list[PlateTrack] = []
        if self._plates:
            found = self._models.plates.detect(frame.image, [v.box for v in vehicles], self._camera.plate_region)
            plates = self._plates.update(found, vehicles, frame.image)
        lap("plates")
        if self._models.reader:
            self._read(frame, plates)
        lap("reading")
        events = self._gate_events(frame).update(frame.index, frame.timestamp, frame.image, vehicles, plates) \
            if self._camera.gate else []
        lap("events")
        return Result(vehicles, plates, events)

    def close(self) -> list[dict]:
        return self._events.close() if self._events else []

    def _read(self, frame: Frame, plates: list[PlateTrack]) -> None:
        settings = self._config.plate_reader
        due = [p for p in plates if not p.finished and frame.index >= p.next_read]
        crops = [crop_plate(frame.image, p.plate.box) for p in due]
        for plate, reading, crop in zip(due, self._models.reader.read(crops), crops):
            plate.next_read = frame.index + settings.every_frames
            plate.add_reading(reading, crop, settings.stable_reads, settings.stable_confidence)

    def _gate_events(self, frame: Frame) -> GateEvents:
        if self._events is None:
            height, width = frame.image.shape[:2]
            settings = self._config.plate_reader
            self._events = GateEvents(
                Gate(self._camera.gate, width, height),
                self.name,
                lost_frames=max(1, round(self._config.tracker.lost_seconds * self._fps)),
                min_confidence=settings.min_confidence if settings else 1.0,
                snapshot_dir=resolve_path(self._config.events.snapshots),
                visits=self._visits,
            )
        return self._events
