"""Loads and validates config/config.yaml."""

import os
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"

VehicleType = Literal["car", "bike", "bus", "truck", "auto-rickshaw"]


class _Strict(BaseModel):
    # A misspelled key should be an error, not a silently ignored setting.
    model_config = ConfigDict(extra="forbid")


Point = tuple[float, float]  # x, y as fractions of the frame


class GateConfig(_Strict):
    """Where vehicles enter and leave: a line with a point on the inside, or an inside area."""

    line: tuple[Point, Point] | None = None
    inside: Point | None = None  # any point on the building side of the line
    polygon: list[Point] | None = None  # the inside area, instead of a line
    margin: float = Field(0.02, ge=0, lt=0.5)  # dead zone around the line, against jitter
    # bottom: where the vehicle meets the ground. Its box's centre moves backwards when the
    # vehicle drives out of the frame's edge, which looks like a crossing.
    anchor: Literal["bottom", "centroid"] = "bottom"

    @model_validator(mode="after")
    def _line_or_polygon(self):
        if (self.line is None) == (self.polygon is None):
            raise ValueError("gate needs either line (with inside) or polygon")
        if self.line is not None and self.inside is None:
            raise ValueError("gate.line needs gate.inside, a point on the building side")
        if self.polygon is not None and len(self.polygon) < 3:
            raise ValueError("gate.polygon needs at least 3 points")
        return self


class CameraConfig(_Strict):
    source: int | str
    max_frames: int | None = Field(None, gt=0)  # optional playback limit for the configured recording
    gate: GateConfig | None = None  # without it there are no entry/exit events
    # Blacked out before anything else sees the frame, e.g. text the camera prints on the video.
    mask: list[tuple[float, float, float, float]] = []
    # Where to look for plates: x1, y1, x2, y2 as fractions of the frame.
    plate_region: tuple[float, float, float, float] = (0, 0, 1, 1)

    @model_validator(mode="after")
    def _region_is_valid(self):
        x1, y1, x2, y2 = self.plate_region
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("plate_region must be [x1, y1, x2, y2] between 0 and 1, with x1 < x2 and y1 < y2")
        return self


class ModelConfig(_Strict):
    weights: str
    class_map: dict[str, VehicleType]


class DetectorConfig(_Strict):
    active: str
    device: str = "auto"
    confidence: float = Field(0.35, gt=0, lt=1)
    image_size: int = 640
    models: dict[str, ModelConfig]

    @model_validator(mode="after")
    def _active_model_exists(self):
        if self.active not in self.models:
            raise ValueError(f"detector.active is '{self.active}', expected one of {list(self.models)}")
        return self


class TrackerConfig(_Strict):
    type: Literal["bytetrack", "botsort"] = "bytetrack"
    low_confidence: float = Field(0.1, gt=0, lt=1)
    lost_seconds: float = Field(1.5, gt=0)


class PlateDetectorConfig(_Strict):
    weights: str
    confidence: float = Field(0.4, gt=0, lt=1)
    image_size: int = 640
    min_vehicle_width: int = 80
    min_width: int = 60
    single_line_ratio: tuple[float, float] = (2.4, 6.0)
    two_line_ratio: tuple[float, float] = (0.8, 2.4)


class PlateReaderConfig(_Strict):
    weights: str
    every_frames: int = Field(5, ge=1)
    stable_reads: int = Field(3, ge=1)  # stop reading a plate once its vote is unchanged this many times
    stable_confidence: float = Field(0.9, ge=0, le=1)  # ...and at least this confident
    min_confidence: float = Field(0.5, ge=0, le=1)  # plates never read with this confidence are dropped


class EventsConfig(_Strict):
    log: str = "data/events.jsonl"  # where events go when there is no database, or it is down
    snapshots: str = "data/snapshots"
    live: str = "data/live"  # the latest annotated frame of each camera, for the dashboard
    fuzzy_max_distance: int = Field(1, ge=0)  # an EXIT plate may differ this much from its ENTRY plate


class DatabaseConfig(_Strict):
    url: str
    review_below: float = Field(0.8, ge=0, le=1)  # events less confident than this need a person's review
    retention_days: int = Field(30, ge=1)  # older events and their snapshots are deleted


class Config(_Strict):
    cameras: dict[str, CameraConfig]
    detector: DetectorConfig
    tracker: TrackerConfig = TrackerConfig()
    plate_detector: PlateDetectorConfig | None = None
    plate_reader: PlateReaderConfig | None = None
    events: EventsConfig = EventsConfig()
    database: DatabaseConfig | None = None  # without it, events only go to events.log


def _expand_env(text: str) -> str:
    """Replace ${NAME} or ${NAME:-default} with an environment variable. ${NAME} must be set."""

    def lookup(match: re.Match) -> str:
        name, default = match.group(1), match.group(3)
        if name in os.environ:
            return os.environ[name]
        if default is None:
            raise ValueError(f"config uses ${{{name}}} but that environment variable is not set")
        return default

    return re.sub(r"\$\{(\w+)(:-([^}]*))?\}", lookup, text)


def load_env_file(path: Path = PROJECT_ROOT / ".env") -> None:
    """Read KEY=VALUE lines from .env. Variables that are already set win, as in Docker Compose."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and not key.lstrip().startswith("#"):
            os.environ.setdefault(key.strip(), value.strip())


def _expand(value):
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    return _expand_env(value) if isinstance(value, str) else value


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    load_env_file()
    # Expanding after parsing keeps comments and special characters in passwords harmless.
    return Config.model_validate(_expand(yaml.safe_load(Path(path).read_text(encoding="utf-8"))))


def resolve_path(path: str) -> Path:
    """Resolve a config path against the project root (absolute paths are kept)."""
    return PROJECT_ROOT / path
