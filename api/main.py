"""Smart Vehicle Monitoring API. Interactive docs: http://localhost:8000/docs"""

import asyncio
import json
import logging
import threading
from collections import Counter
from contextlib import asynccontextmanager
from datetime import date, datetime, time, timedelta
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from api import schemas
from api.auth import admin, check_password, current_user, make_token, seed_users
from api.database import engine, get_session, live_dir, settings, snapshot_dir
from db.models import Camera, User, VehicleEvent, Visit, WatchlistEntry
from db.retention import delete_old
from db.store import update_corrected_visit, watchlist_reason

log = logging.getLogger("api")


def _retention_loop(stop: threading.Event) -> None:
    while not stop.is_set():
        try:
            with sessionmaker(engine())() as session:
                count = delete_old(session, settings().database.retention_days, snapshot_dir())
            if count:
                log.info("retention: deleted %d old events", count)
        except Exception:
            log.exception("retention job failed")
        stop.wait(24 * 3600)


@asynccontextmanager
async def lifespan(_: FastAPI):
    with sessionmaker(engine())() as session:
        seed_users(session)
    stop = threading.Event()
    threading.Thread(target=_retention_loop, args=(stop,), daemon=True).start()
    yield
    stop.set()


app = FastAPI(title="Smart Vehicle Monitoring API", version="1.0", lifespan=lifespan)


@app.get("/health", tags=["system"])
def health() -> dict:
    return {"status": "ok"}


@app.post("/auth/token", response_model=schemas.Token, tags=["auth"])
def login(form: OAuth2PasswordRequestForm = Depends(), session: Session = Depends(get_session)):
    user = session.scalar(select(User).where(User.username == form.username))
    if user is None or not check_password(form.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "wrong username or password")
    return schemas.Token(access_token=make_token(user), role=user.role)


@app.get("/me", response_model=schemas.Me, tags=["auth"])
def me(user: User = Depends(current_user)):
    return schemas.Me(username=user.username, role=user.role)


# ---- events ------------------------------------------------------------------------------------


def _event_filters(plate, start, end, direction, camera, needs_review, watchlist_hit) -> list:
    filters = []
    if plate:
        filters.append(VehicleEvent.plate.ilike(f"%{plate.strip().upper()}%"))
    if start:
        filters.append(VehicleEvent.event_time >= start)
    if end:
        filters.append(VehicleEvent.event_time <= end)
    if direction:
        filters.append(VehicleEvent.direction == direction)
    if camera:
        filters.append(VehicleEvent.camera_id == camera)
    if needs_review is not None:
        filters.append(VehicleEvent.needs_review == needs_review)
    if watchlist_hit is not None:
        filters.append(VehicleEvent.watchlist_hit == watchlist_hit)
    return filters


@app.get("/events", response_model=schemas.Page[schemas.Event], tags=["events"])
def list_events(
    plate: str | None = Query(None, description="part of a plate, e.g. MH02"),
    start: datetime | None = None,
    end: datetime | None = None,
    direction: Literal["ENTRY", "EXIT"] | None = None,
    camera: str | None = None,
    needs_review: bool | None = None,
    watchlist_hit: bool | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
    _: User = Depends(current_user),
):
    filters = _event_filters(plate, start, end, direction, camera, needs_review, watchlist_hit)
    total = session.scalar(select(func.count()).select_from(VehicleEvent).where(*filters))
    rows = session.scalars(
        select(VehicleEvent).where(*filters).order_by(VehicleEvent.event_time.desc(), VehicleEvent.id.desc())
        .limit(limit).offset(offset)
    ).all()
    return schemas.Page[schemas.Event](total=total, items=rows)


def _get_event(session: Session, event_id: int) -> VehicleEvent:
    row = session.get(VehicleEvent, event_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such event")
    return row


@app.get("/events/{event_id}", response_model=schemas.Event, tags=["events"])
def get_event(event_id: int, session: Session = Depends(get_session), _: User = Depends(current_user)):
    return _get_event(session, event_id)


@app.patch("/events/{event_id}", response_model=schemas.Event, tags=["events"])
def correct_plate(event_id: int, body: schemas.PlateCorrection, session: Session = Depends(get_session),
                  user: User = Depends(admin)):
    """Correct the plate of an event by hand. The OCR reading is kept in original_plate."""
    row = _get_event(session, event_id)
    # Corrections can move an exit between visits, so serialize them per camera.
    session.get(Camera, row.camera_id, with_for_update=True)
    session.refresh(row)
    if row.original_plate is None:
        row.original_plate = row.plate or ""
    row.plate = body.plate
    row.needs_review = False
    row.corrected_by, row.corrected_at = user.username, datetime.now()
    row.watchlist_reason = watchlist_reason(session, row.plate)
    row.watchlist_hit = row.watchlist_reason is not None
    update_corrected_visit(session, row, settings().events.fuzzy_max_distance)
    session.commit()
    return row


# ---- visits and statistics ---------------------------------------------------------------------


@app.get("/visits", response_model=schemas.Page[schemas.VisitOut], tags=["visits"])
def list_visits(
    plate: str | None = None,
    open: bool | None = Query(None, description="true: vehicles still inside"),
    start: datetime | None = None,
    end: datetime | None = None,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: Session = Depends(get_session),
    _: User = Depends(current_user),
):
    filters = []
    if plate:
        filters.append(Visit.plate.ilike(f"%{plate.strip().upper()}%"))
    if open is not None:
        filters.append(Visit.exit_event_id.is_(None) if open else Visit.exit_event_id.is_not(None))
    if start:
        filters.append(Visit.entry_time >= start)
    if end:
        filters.append(Visit.entry_time <= end)
    total = session.scalar(select(func.count()).select_from(Visit).where(*filters))
    rows = session.scalars(select(Visit).where(*filters).order_by(Visit.entry_time.desc()).limit(limit).offset(offset)).all()
    return schemas.Page[schemas.VisitOut](total=total, items=rows)


@app.get("/stats/daily", response_model=schemas.DailyStats, tags=["visits"])
def daily_stats(day: date = Query(default_factory=date.today, alias="date"), camera: str | None = None,
                session: Session = Depends(get_session), _: User = Depends(current_user)):
    start, end = datetime.combine(day, time()), datetime.combine(day + timedelta(days=1), time())
    filters = [VehicleEvent.event_time >= start, VehicleEvent.event_time < end]
    if camera:
        filters.append(VehicleEvent.camera_id == camera)
    rows = session.execute(
        select(VehicleEvent.direction, VehicleEvent.event_time, VehicleEvent.vehicle_type, VehicleEvent.plate,
               VehicleEvent.needs_review, VehicleEvent.watchlist_hit).where(*filters)
    ).all()
    entries, exits = [0] * 24, [0] * 24
    for row in rows:
        (entries if row.direction == "ENTRY" else exits)[row.event_time.hour] += 1
    totals = [a + b for a, b in zip(entries, exits)]
    visit_filters = [Visit.exit_time >= start, Visit.exit_time < end]
    if camera:
        visit_filters.append(Visit.camera_id == camera)
    dwell = session.scalar(select(func.avg(Visit.dwell_seconds)).where(*visit_filters))
    return schemas.DailyStats(
        date=day.isoformat(),
        camera_id=camera,
        entries=sum(entries),
        exits=sum(exits),
        entries_per_hour=entries,
        exits_per_hour=exits,
        peak_hour=totals.index(max(totals)) if any(totals) else None,
        by_vehicle_type=dict(Counter(r.vehicle_type or "unknown" for r in rows if r.direction == "ENTRY")),
        average_dwell_seconds=round(dwell, 1) if dwell is not None else None,
        unique_plates=len({r.plate for r in rows if r.plate}),
        needs_review=sum(r.needs_review for r in rows),
        watchlist_hits=sum(r.watchlist_hit for r in rows),
    )


@app.get("/cameras", tags=["system"])
def cameras(session: Session = Depends(get_session), _: User = Depends(current_user)) -> list[str]:
    return list(session.scalars(select(Camera.id).order_by(Camera.id)))


# ---- watchlist ---------------------------------------------------------------------------------


@app.get("/watchlist", response_model=list[schemas.WatchlistOut], tags=["watchlist"])
def list_watchlist(session: Session = Depends(get_session), _: User = Depends(current_user)):
    return session.scalars(select(WatchlistEntry).order_by(WatchlistEntry.plate)).all()


def _get_watch(session: Session, entry_id: int) -> WatchlistEntry:
    row = session.get(WatchlistEntry, entry_id)
    if row is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such watchlist entry")
    return row


@app.get("/watchlist/{entry_id}", response_model=schemas.WatchlistOut, tags=["watchlist"])
def get_watch(entry_id: int, session: Session = Depends(get_session), _: User = Depends(current_user)):
    return _get_watch(session, entry_id)


@app.post("/watchlist", response_model=schemas.WatchlistOut, status_code=201, tags=["watchlist"])
def add_watch(body: schemas.WatchlistIn, session: Session = Depends(get_session), user: User = Depends(admin)):
    if session.scalar(select(WatchlistEntry).where(WatchlistEntry.plate == body.plate)):
        raise HTTPException(status.HTTP_409_CONFLICT, "plate is already on the watchlist")
    row = WatchlistEntry(plate=body.plate, reason=body.reason, added_by=user.username)
    session.add(row)
    session.commit()
    return row


@app.put("/watchlist/{entry_id}", response_model=schemas.WatchlistOut, tags=["watchlist"])
def update_watch(entry_id: int, body: schemas.WatchlistIn, session: Session = Depends(get_session),
                 _: User = Depends(admin)):
    row = _get_watch(session, entry_id)
    row.plate, row.reason = body.plate, body.reason
    session.commit()
    return row


@app.delete("/watchlist/{entry_id}", status_code=204, tags=["watchlist"])
def delete_watch(entry_id: int, session: Session = Depends(get_session), _: User = Depends(admin)):
    session.delete(_get_watch(session, entry_id))
    session.commit()


# ---- live feed and images ----------------------------------------------------------------------


def new_events(session: Session, after_id: int) -> list[VehicleEvent]:
    return list(session.scalars(select(VehicleEvent).where(VehicleEvent.id > after_id).order_by(VehicleEvent.id)))


@app.get("/live", tags=["live"])
async def live(request: Request, after_id: int | None = None, _: User = Depends(current_user)):
    """Server-Sent Events: one `event` message per new vehicle event. With a browser EventSource,
    pass the token as ?token=..."""

    async def stream():
        last = after_id
        if last is None:
            with sessionmaker(engine())() as session:
                last = session.scalar(select(func.max(VehicleEvent.id))) or 0
        idle = 0
        while not await request.is_disconnected():
            with sessionmaker(engine())() as session:
                rows = await asyncio.to_thread(new_events, session, last)
                payloads = [schemas.Event.model_validate(r).model_dump_json() for r in rows]
            for row, payload in zip(rows, payloads):
                last = row.id
                yield f"id: {row.id}\nevent: vehicle_event\ndata: {payload}\n\n"
            idle = 0 if rows else idle + 1
            if idle >= 15:  # a comment every 15 s keeps proxies from closing the stream
                idle = 0
                yield ": keep-alive\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


def _file_inside(root, relative: str):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "no such image")
    return path


@app.get("/snapshots/{path:path}", tags=["live"])
def snapshot(path: str, _: User = Depends(current_user)):
    return FileResponse(_file_inside(snapshot_dir(), path), media_type="image/jpeg")


@app.get("/live/frame/{camera_id}", tags=["live"])
def live_frame(camera_id: str, _: User = Depends(current_user)):
    """The latest annotated frame the pipeline saved for this camera."""
    path = _file_inside(live_dir(), f"{camera_id}.jpg")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-store",
                        "X-Frame-Time": datetime.fromtimestamp(path.stat().st_mtime).isoformat()})
