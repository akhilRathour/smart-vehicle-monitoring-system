"""Imports events saved to a JSONL file while the database was down. Safe to run twice.

Usage: python -m db.import_jsonl [file]      (default: events.log from the config)
"""

import argparse
import json
from pathlib import Path

from sqlalchemy.orm import Session

from db.store import make_engine, store_events
from pipeline.config import load_config, resolve_path


def relative_snapshot(path: str | None, snapshot_dir: Path) -> str | None:
    """Older events stored full paths; the database keeps them relative to the snapshot folder."""
    if not path:
        return path
    full = Path(path)
    try:
        return full.relative_to(snapshot_dir).as_posix() if full.is_absolute() else path
    except ValueError:
        return full.as_posix()


def main() -> None:
    config = load_config()
    if config.database is None:
        raise SystemExit("no database section in config/config.yaml")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path, nargs="?", default=resolve_path(config.events.log))
    args = parser.parse_args()

    snapshots = resolve_path(config.events.snapshots).resolve()
    events = [json.loads(line) for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    for event in events:
        for key in ("plate_snapshot", "vehicle_snapshot"):
            event[key] = relative_snapshot(event.get(key), snapshots)
    engine = make_engine(config.database.url)
    with Session(engine) as session, session.begin():
        added = store_events(session, events, config.database.review_below, config.events.fuzzy_max_distance)
    print(f"{len(added)} of {len(events)} events imported ({len(events) - len(added)} were already there)")


if __name__ == "__main__":
    main()
