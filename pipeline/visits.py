"""Pairs each EXIT with the ENTRY of the same plate, to measure how long a vehicle stayed."""

from dataclasses import dataclass

from ocr.plate_format import edit_distance


@dataclass
class OpenVisit:
    entry_event_id: str
    plate: str
    timestamp: float  # seconds since the epoch


@dataclass
class Visit:
    entry_event_id: str
    dwell_seconds: float
    fuzzy_match: bool  # the plates differ by a character: probably one of them was misread


class VisitBook:
    """Open visits of one camera: vehicles that entered and have not left yet."""

    def __init__(self, max_distance: int = 1):
        self._max_distance = max_distance
        self._open: dict[str, OpenVisit] = {}  # plate -> its latest entry

    def load(self, visits: list[OpenVisit]) -> None:
        """Continue visits that were still open when the pipeline last stopped."""
        for visit in sorted(visits, key=lambda v: v.timestamp):
            self._open[visit.plate] = visit

    def enter(self, event_id: str, plate: str, timestamp: float) -> None:
        self._open[plate] = OpenVisit(event_id, plate, timestamp)

    def leave(self, plate: str, timestamp: float) -> Visit | None:
        """Close the visit of this plate. Without an exact match, take the closest open plate
        within max_distance edits, the most recent entry first."""
        entry = self._open.pop(plate, None)
        fuzzy = False
        if entry is None and self._max_distance > 0:
            near = [v for v in self._open.values() if edit_distance(v.plate, plate) <= self._max_distance]
            if near:
                entry = max(near, key=lambda v: (-edit_distance(v.plate, plate), v.timestamp))
                del self._open[entry.plate]
                fuzzy = True
        if entry is None:
            return None
        return Visit(entry.entry_event_id, round(timestamp - entry.timestamp, 1), fuzzy)
