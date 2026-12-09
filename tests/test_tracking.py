from collections import Counter

import numpy as np
import pytest

from detection.plate_detector import Plate, is_plausible, remove_duplicates
from detection.vehicle_detector import Detection
from pipeline.config import PlateDetectorConfig, TrackerConfig
from tracking.id_switches import IdSwitchLog
from tracking.plate_tracker import PlateTracker
from tracking.vehicle_tracker import Track, VehicleTracker

IMAGE = np.zeros((720, 1280, 3), np.uint8)


def car(x, confidence=0.9, kind="car"):
    return Detection((x, 300, x + 200, 450), kind, confidence)


@pytest.fixture(params=["bytetrack", "botsort"])
def tracker(request):
    return VehicleTracker(TrackerConfig(type=request.param, lost_seconds=1), 0.35, fps=10)


def test_moving_vehicle_keeps_one_id_and_majority_type(tracker):
    kinds = ["car", "car", "truck", "car", "car"]
    tracks = [tracker.update([car(10 * i, kind=k)], IMAGE) for i, k in enumerate(kinds)]
    assert {t.id for frame in tracks for t in frame} == {1}
    assert tracks[-1][0].vehicle_type == "car"


def test_weak_detection_continues_a_track_but_does_not_start_one(tracker):
    assert tracker.update([car(0, 0.2)], IMAGE) == []
    for i in range(3):
        tracker.update([car(10 * i)], IMAGE)
    assert len(tracker.update([car(30, 0.2)], IMAGE)) == 1


def test_briefly_hidden_vehicle_keeps_its_id_and_long_gone_one_is_forgotten(tracker):
    for _ in range(3):
        first = tracker.update([car(100)], IMAGE)[0].id
    for _ in range(4):
        tracker.update([], IMAGE)
    # A returning vehicle is confirmed at once because its track is still known.
    assert tracker.update([car(100)], IMAGE)[0].id == first
    for _ in range(20):
        tracker.update([], IMAGE)
    assert tracker._tracks == {}


def moving_plate(x):
    return Plate((x, 400, x + 80, 420), 0.8)


def test_plate_keeps_its_id_and_its_vehicle_after_the_vehicle_box_is_lost():
    tracker = PlateTracker(lost_seconds=1, min_confidence=0.4, fps=10)
    vehicles = [Track(7, box=(0, 300, 400, 450)), Track(8, box=(0, 0, 1280, 720))]
    # Moves more than its own width each frame. No vehicle is seen at first or at the end.
    seen = [tracker.update([moving_plate(100 * i)], v, IMAGE) for i, v in enumerate([[], [], vehicles, [], []])]
    assert {t.id for frame in seen for t in frame} == {1}
    assert seen[-1][0].vehicle_id == 7  # the smaller of the two boxes around it


def test_plate_without_a_vehicle_is_still_tracked():
    tracker = PlateTracker(lost_seconds=1, min_confidence=0.4, fps=10)
    tracks = [tracker.update([moving_plate(5 * i)], [], IMAGE) for i in range(3)]
    assert [t.vehicle_id for t in tracks[-1]] == [None]


def test_plate_filters_and_duplicates():
    config = PlateDetectorConfig(weights="x.pt")
    assert is_plausible((0, 0, 120, 30), config)  # one line
    assert is_plausible((0, 0, 120, 80), config)  # two lines
    assert not is_plausible((0, 0, 40, 10), config)  # too small
    assert not is_plausible((0, 0, 400, 40), config)  # bus route sign
    whole, half = Plate((0, 0, 100, 30), 0.9), Plate((50, 0, 100, 30), 0.6)
    assert remove_duplicates([half, whole]) == [whole]


def test_id_switch_is_found_only_when_the_new_track_is_near_and_soon():
    log = IdSwitchLog()

    def see(track_id, frames, x):
        for frame in frames:
            log.update(frame, [Track(track_id, box=(x, 300, x + 200, 450), type_votes=Counter(car=1))])

    see(1, range(0, 10), x=0)
    see(2, range(12, 20), x=20)  # same place, 3 frames later
    see(3, range(22, 30), x=900)  # far away
    see(4, range(80, 90), x=900)  # same place, much later
    assert [(s.old_id, s.new_id, s.gap) for s in log.find()] == [(1, 2, 3)]
