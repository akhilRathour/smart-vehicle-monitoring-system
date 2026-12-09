"""Saves pipeline events, with their visits and watchlist flags."""

import uuid
from collections.abc import Iterable
from datetime import datetime

from sqlalchemy import create_engine, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from db.models import Camera, VehicleEvent, Visit, WatchlistEntry
from ocr.plate_format import edit_distance
from pipeline.visits import OpenVisit


def make_engine(url: str) -> Engine:
    connect_args = {"connect_timeout": 3} if url.startswith("postgresql") else {}
    return create_engine(url, pool_pre_ping=True, connect_args=connect_args)


def event_uid(event: dict) -> uuid.UUID:
    """The pipeline's own ID, or one derived from the content for events logged before IDs existed."""
    if event.get("event_id"):
        return uuid.UUID(event["event_id"])
    key = f"{event['camera_id']}|{event['timestamp']}|{event['direction']}|{event.get('track_id')}|{event.get('plate')}"
    return uuid.uuid5(uuid.NAMESPACE_URL, key)


def needs_review(plate: str | None, confidence: float | None, review_below: float) -> bool:
    return plate is None or confidence is None or confidence < review_below


def watchlist_reason(session: Session, plate: str | None) -> str | None:
    if not plate:
        return None
    return session.scalar(select(WatchlistEntry.reason).where(WatchlistEntry.plate == plate))


def store_events(session: Session, events: Iterable[dict], review_below: float, fuzzy_max_distance: int = 1) -> list[VehicleEvent]:
    """Add events that are not stored yet, oldest first. Returns the new rows. Does not commit."""
    added = []
    for event in sorted(events, key=lambda e: e["timestamp"]):
        uid = event_uid(event)
        if session.scalar(select(VehicleEvent.id).where(VehicleEvent.event_uid == uid)):
            continue
        if session.get(Camera, event["camera_id"]) is None:
            session.add(Camera(id=event["camera_id"]))
            session.flush()
        reason = watchlist_reason(session, event["plate"])
        row = VehicleEvent(
            event_uid=uid,
            plate=event["plate"],
            confidence=event["confidence"],
            vehicle_type=event["vehicle_type"],
            direction=event["direction"],
            event_time=datetime.fromisoformat(event["timestamp"]),
            camera_id=event["camera_id"],
            track_id=event.get("track_id"),
            plate_img=event.get("plate_snapshot"),
            vehicle_img=event.get("vehicle_snapshot"),
            needs_review=needs_review(event["plate"], event["confidence"], review_below),
            watchlist_hit=reason is not None,
            watchlist_reason=reason,
        )
        session.add(row)
        session.flush()
        if row.plate and row.direction == "ENTRY":
            session.add(Visit(plate=row.plate, camera_id=row.camera_id, entry_event_id=row.id, entry_time=row.event_time))
        elif row.plate and row.direction == "EXIT":
            preferred = event.get("entry_event_id")
            _close_visit(session, row, fuzzy_max_distance, uuid.UUID(preferred) if preferred else None)
        added.append(row)
    return added


def _close_visit(session: Session, exit_row: VehicleEvent, max_distance: int,
                 preferred: uuid.UUID | None = None) -> None:
    """Use a valid pipeline match, then choose by edit distance and most recent entry."""
    open_visits = select(Visit).where(Visit.exit_event_id.is_(None), Visit.camera_id == exit_row.camera_id,
                                      Visit.entry_time <= exit_row.event_time)
    if preferred is not None:
        visit = session.scalar(open_visits.join(Visit.entry_event).where(
            VehicleEvent.event_uid == preferred).with_for_update(of=Visit))
        if visit is not None and edit_distance(visit.plate, exit_row.plate) <= max_distance:
            _set_exit(visit, exit_row)
            return

    recent = open_visits.order_by(Visit.entry_time.desc(), Visit.id.desc()).with_for_update()
    exact = session.scalar(recent.where(Visit.plate == exit_row.plate).limit(1))
    if exact is not None:
        _set_exit(exact, exit_row)
    elif max_distance:
        candidates = session.scalars(recent.where(Visit.plate != exit_row.plate)).all()
        if candidates:
            closest = min(candidates, key=lambda visit: edit_distance(visit.plate, exit_row.plate))
            if edit_distance(closest.plate, exit_row.plate) <= max_distance:
                _set_exit(closest, exit_row)


def _set_exit(visit: Visit, exit_row: VehicleEvent | None) -> None:
    visit.exit_event_id = exit_row.id if exit_row else None
    visit.exit_time = exit_row.event_time if exit_row else None
    visit.dwell_seconds = round((exit_row.event_time - visit.entry_time).total_seconds(), 1) if exit_row else None
    visit.fuzzy_match = exit_row is not None and visit.plate != exit_row.plate


def update_corrected_visit(session: Session, event: VehicleEvent, max_distance: int) -> None:
    """Refresh the affected visit after review, including events that previously had no plate."""
    if event.direction == "EXIT":
        previous = session.scalar(select(Visit).where(Visit.exit_event_id == event.id).with_for_update())
        if previous is not None:
            _set_exit(previous, None)
        _close_visit(session, event, max_distance)
        return

    visit = session.scalar(select(Visit).where(Visit.entry_event_id == event.id).with_for_update())
    if visit is None:
        visit = Visit(plate=event.plate, camera_id=event.camera_id, entry_event_id=event.id, entry_time=event.event_time)
        session.add(visit)
    else:
        visit.plate = event.plate
        if visit.exit_event_id is not None:
            previous_exit = session.get(VehicleEvent, visit.exit_event_id)
            if edit_distance(visit.plate, previous_exit.plate) <= max_distance:
                _set_exit(visit, previous_exit)
                return
            _set_exit(visit, None)
            _close_visit(session, previous_exit, max_distance)

    already_paired = select(Visit.id).where(Visit.exit_event_id == VehicleEvent.id).exists()
    exit_row = session.scalar(select(VehicleEvent).where(
        VehicleEvent.camera_id == event.camera_id,
        VehicleEvent.direction == "EXIT",
        VehicleEvent.plate == event.plate,
        VehicleEvent.event_time >= event.event_time,
        ~already_paired,
    ).order_by(VehicleEvent.event_time, VehicleEvent.id).limit(1))
    if exit_row is not None:
        _set_exit(visit, exit_row)


def open_visits(session: Session, camera_id: str) -> list[OpenVisit]:
    """Vehicles still inside, for the pipeline to continue after a restart."""
    rows = session.execute(
        select(Visit.plate, Visit.entry_time, VehicleEvent.event_uid)
        .join(Visit.entry_event)
        .where(Visit.exit_event_id.is_(None), Visit.camera_id == camera_id)
    ).all()
    return [OpenVisit(str(uid), plate, entry_time.timestamp()) for plate, entry_time, uid in rows]
