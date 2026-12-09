"""Finds likely ID switches: a vehicle's track ends and a new one starts nearby moments later."""

from dataclasses import dataclass
from math import dist, hypot

from tracking.vehicle_tracker import Track


@dataclass
class _Span:
    id: int
    vehicle_type: str
    first_frame: int
    first_box: tuple[int, int, int, int]
    last_frame: int
    last_box: tuple[int, int, int, int]


@dataclass
class IdSwitch:
    old_id: int
    new_id: int
    frame: int  # where the new track starts
    gap: int  # frames since the old track was last seen
    old_type: str
    new_type: str


def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _diagonal(box):
    return hypot(box[2] - box[0], box[3] - box[1])


class IdSwitchLog:
    """Remembers every track, so use it on recordings rather than on a camera that never stops."""

    def __init__(self):
        self._spans: dict[int, _Span] = {}

    def update(self, frame: int, tracks: list[Track]) -> None:
        for t in tracks:
            span = self._spans.setdefault(t.id, _Span(t.id, t.vehicle_type, frame, t.box, frame, t.box))
            span.last_frame, span.last_box, span.vehicle_type = frame, t.box, t.vehicle_type

    def find(self, max_gap: int = 15) -> list[IdSwitch]:
        """Pair tracks whose boxes are within half a vehicle's length and of similar size, closest first."""
        pairs = []
        for old in self._spans.values():
            for new in self._spans.values():
                gap = new.first_frame - old.last_frame
                if not 0 < gap <= max_gap:
                    continue
                sizes = sorted((_diagonal(old.last_box), _diagonal(new.first_box)))
                distance = dist(_centre(old.last_box), _centre(new.first_box)) / sizes[1]
                if distance <= 0.5 and sizes[1] <= 1.6 * sizes[0]:
                    pairs.append((distance, old, new))

        switches, ended, started = [], set(), set()
        for _, old, new in sorted(pairs, key=lambda p: p[0]):
            if old.id not in ended and new.id not in started:
                ended.add(old.id)
                started.add(new.id)
                gap = new.first_frame - old.last_frame
                switches.append(IdSwitch(old.id, new.id, new.first_frame, gap, old.vehicle_type, new.vehicle_type))
        return sorted(switches, key=lambda s: s.frame)
