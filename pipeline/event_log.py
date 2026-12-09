"""The JSONL event log: used without a database, and as the fallback when it is down."""

import json
from pathlib import Path

from pipeline.visits import OpenVisit


def append_jsonl(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        for event in events:
            file.write(json.dumps(event) + "\n")


class JsonlWriter:
    """Used when there is no database in the config."""

    def __init__(self, path: Path):
        self._path = path

    def put(self, events: list[dict]) -> None:
        if events:
            append_jsonl(self._path, events)

    def open_visits(self, camera_id: str) -> list[OpenVisit]:
        return []

    def close(self) -> None:
        pass
