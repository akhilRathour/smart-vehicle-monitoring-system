"""What the API sends and accepts."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ocr.plate_format import normalize


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    role: str


class Me(BaseModel):
    username: str
    role: str


class Event(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    plate: str | None
    original_plate: str | None
    confidence: float | None
    vehicle_type: str | None
    direction: str
    event_time: datetime
    camera_id: str
    track_id: int | None
    plate_img: str | None
    vehicle_img: str | None
    needs_review: bool
    watchlist_hit: bool
    watchlist_reason: str | None
    corrected_by: str | None
    corrected_at: datetime | None


class Page[T](BaseModel):
    total: int
    items: list[T]


class PlateCorrection(BaseModel):
    plate: str = Field(min_length=4, max_length=12)

    @field_validator("plate", mode="before")
    @classmethod
    def _normalize(cls, value):  # before the length check: "ka 02 mn 1826" is a 10-character plate
        return normalize(value) if isinstance(value, str) else value


class VisitOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    plate: str
    camera_id: str
    entry_event_id: int
    exit_event_id: int | None
    entry_time: datetime
    exit_time: datetime | None
    dwell_seconds: float | None
    fuzzy_match: bool


class WatchlistIn(BaseModel):
    plate: str = Field(min_length=4, max_length=12)
    reason: str = Field(min_length=1, max_length=500)

    @field_validator("plate", mode="before")
    @classmethod
    def _normalize(cls, value):  # before the length check: "ka 02 mn 1826" is a 10-character plate
        return normalize(value) if isinstance(value, str) else value


class WatchlistOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    plate: str
    reason: str
    added_at: datetime
    added_by: str | None


class DailyStats(BaseModel):
    date: str
    camera_id: str | None
    entries: int
    exits: int
    entries_per_hour: list[int]  # 24 values, hour 0 to 23
    exits_per_hour: list[int]
    peak_hour: int | None  # the hour with most entries and exits together
    by_vehicle_type: dict[str, int]
    average_dwell_seconds: float | None  # of visits that ended that day
    unique_plates: int
    needs_review: int
    watchlist_hits: int
