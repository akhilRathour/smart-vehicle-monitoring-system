"""Database tables. Change them with an Alembic migration: alembic revision --autogenerate -m "..." """

import uuid
from datetime import datetime

from sqlalchemy import BigInteger, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, Uuid, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Camera(Base):
    __tablename__ = "cameras"

    id: Mapped[str] = mapped_column(String(50), primary_key=True)  # the camera's name in config.yaml
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, server_default=func.now())


class VehicleEvent(Base):
    __tablename__ = "vehicle_events"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    event_uid: Mapped[uuid.UUID] = mapped_column(Uuid, unique=True)  # made by the pipeline; makes imports repeatable
    plate: Mapped[str | None] = mapped_column(String(12), index=True)
    original_plate: Mapped[str | None] = mapped_column(String(12))  # what OCR read, if a person corrected it
    confidence: Mapped[float | None] = mapped_column(Float)
    vehicle_type: Mapped[str | None] = mapped_column(String(20))
    direction: Mapped[str] = mapped_column(String(5))  # ENTRY or EXIT
    event_time: Mapped[datetime] = mapped_column(DateTime, index=True)  # local time of the site
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"), index=True)
    track_id: Mapped[int | None] = mapped_column(Integer)
    plate_img: Mapped[str | None] = mapped_column(String(255))  # relative to the snapshot folder
    vehicle_img: Mapped[str | None] = mapped_column(String(255))
    needs_review: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    watchlist_hit: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    watchlist_reason: Mapped[str | None] = mapped_column(Text)
    corrected_by: Mapped[str | None] = mapped_column(String(50))
    corrected_at: Mapped[datetime | None] = mapped_column(DateTime)


class Visit(Base):
    """One stay: an ENTRY and, once the vehicle has left, its EXIT."""

    __tablename__ = "visits"

    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    plate: Mapped[str] = mapped_column(String(12), index=True)
    camera_id: Mapped[str] = mapped_column(ForeignKey("cameras.id"))
    entry_event_id: Mapped[int] = mapped_column(ForeignKey("vehicle_events.id", ondelete="CASCADE"), unique=True)
    exit_event_id: Mapped[int | None] = mapped_column(ForeignKey("vehicle_events.id", ondelete="SET NULL"))
    entry_time: Mapped[datetime] = mapped_column(DateTime, index=True)
    exit_time: Mapped[datetime | None] = mapped_column(DateTime)
    dwell_seconds: Mapped[float | None] = mapped_column(Float)
    fuzzy_match: Mapped[bool] = mapped_column(Boolean, default=False)

    entry_event: Mapped[VehicleEvent] = relationship(foreign_keys=[entry_event_id])


class WatchlistEntry(Base):
    __tablename__ = "watchlist"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    plate: Mapped[str] = mapped_column(String(12), unique=True)
    reason: Mapped[str] = mapped_column(Text)
    added_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, server_default=func.now())
    added_by: Mapped[str | None] = mapped_column(String(50))


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(10))  # admin or viewer
