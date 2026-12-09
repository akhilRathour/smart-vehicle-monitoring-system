"""Writes events from the pipeline without slowing it down."""

import logging
import queue
import threading
from pathlib import Path

from sqlalchemy.orm import Session

from db.store import make_engine, open_visits, store_events
from pipeline.event_log import append_jsonl
from pipeline.visits import OpenVisit

log = logging.getLogger(__name__)


class DatabaseWriter:
    """A background thread saves events in batches. If the database is unreachable, the batch goes to
    the fallback file instead; import it later with: python -m db.import_jsonl"""

    def __init__(self, url: str, fallback: Path, review_below: float, fuzzy_max_distance: int,
                 batch_size: int = 50, wait_seconds: float = 0.5):
        self._engine = make_engine(url)
        self._fallback = fallback
        self._review_below = review_below
        self._fuzzy = fuzzy_max_distance
        self._batch_size = batch_size
        self._wait = wait_seconds
        self._queue: queue.Queue[dict | None] = queue.Queue()
        self.saved = self.fell_back = 0
        self._thread = threading.Thread(target=self._run, name="event-writer", daemon=True)
        self._thread.start()

    def put(self, events: list[dict]) -> None:
        for event in events:
            self._queue.put(event)

    def open_visits(self, camera_id: str) -> list[OpenVisit]:
        try:
            with Session(self._engine) as session:
                return open_visits(session, camera_id)
        except Exception as error:  # the database may be down; the pipeline must still run
            log.warning("database unreachable, starting without open visits: %s", type(error).__name__)
            return []

    def close(self) -> None:
        self._queue.put(None)
        self._thread.join()
        self._engine.dispose()

    def _run(self) -> None:
        stopping = False
        while not stopping:
            batch = []
            try:
                item = self._queue.get(timeout=self._wait)
                while True:
                    if item is None:
                        stopping = True
                        break
                    batch.append(item)
                    if len(batch) >= self._batch_size:
                        break
                    item = self._queue.get_nowait()
            except queue.Empty:
                pass
            if batch:
                self._save(batch)

    def _save(self, batch: list[dict]) -> None:
        try:
            with Session(self._engine) as session, session.begin():
                store_events(session, batch, self._review_below, self._fuzzy)
            self.saved += len(batch)
        except Exception as error:
            log.warning("database write failed (%s); %d events saved to %s", type(error).__name__, len(batch), self._fallback)
            append_jsonl(self._fallback, batch)
            self.fell_back += len(batch)
