"""Deletes events and their snapshots once they are older than database.retention_days.

Usage: python -m db.retention        (the API also runs it once a day)
"""

from datetime import datetime, timedelta
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from db.models import VehicleEvent, Visit


def delete_old(session: Session, retention_days: int, snapshot_dir: Path, now: datetime | None = None) -> int:
    """Delete events (and visits that start with them) older than the limit. Returns how many events. Commits."""
    cutoff = (now or datetime.now()) - timedelta(days=retention_days)
    old = session.execute(
        select(VehicleEvent.id, VehicleEvent.plate_img, VehicleEvent.vehicle_img).where(VehicleEvent.event_time < cutoff)
    ).all()
    ids = [row.id for row in old]
    if ids:
        session.execute(delete(Visit).where(Visit.entry_event_id.in_(ids)))
        session.execute(Visit.__table__.update().where(Visit.exit_event_id.in_(ids)).values(exit_event_id=None))
        session.execute(delete(VehicleEvent).where(VehicleEvent.id.in_(ids)))
    session.commit()
    root = snapshot_dir.resolve()
    for row in old:
        for image in (row.plate_img, row.vehicle_img):
            if image and (root / image).resolve().is_relative_to(root):
                (root / image).unlink(missing_ok=True)
    return len(ids)


def main() -> None:
    from db.store import make_engine
    from pipeline.config import load_config, resolve_path

    config = load_config()
    if config.database is None:
        raise SystemExit("no database section in config/config.yaml")
    with Session(make_engine(config.database.url)) as session:
        count = delete_old(session, config.database.retention_days, resolve_path(config.events.snapshots))
    print(f"deleted {count} events older than {config.database.retention_days} days")


if __name__ == "__main__":
    main()
