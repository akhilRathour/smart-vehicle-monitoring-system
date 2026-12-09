from collections import Counter

import numpy as np
import pytest

from detection.plate_detector import Plate
from ocr.plate_format import fix_lookalikes
from ocr.plate_reader import Reading
from ocr.voting import vote
from pipeline.config import GateConfig
from pipeline.gate import Gate, GateEvents
from pipeline.visits import VisitBook
from tracking.plate_tracker import PlateTrack
from tracking.vehicle_tracker import Track

IMAGE = np.zeros((100, 100, 3), np.uint8)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("MH12AB1234", "MH12AB1234"),  # already valid
        ("MH12AB1Z34", "MH12AB1234"),  # Z in a digit position
        ("MHI2AB1234", "MH12AB1234"),  # I in a digit position
        ("0D02AB1234", "OD02AB1234"),  # 0 in a state code
        ("MH12A81234", "MH12AB1234"),  # 8 in a letter position
        ("22BH1234AA", "22BH1234AA"),  # BH series
        ("22811234AA", None),  # 1 for H is not a look-alike swap
        ("MH12AB1634", "MH12AB1634"),  # 6/0 in a digit position is left alone
        ("XX12AB1234", None),  # no such state
        ("MH12", None),
    ],
)
def test_lookalike_fixes_only_where_the_format_forces_them(text, expected):
    assert fix_lookalikes(text) == expected


def test_vote_per_character_weighted_by_confidence():
    readings = [Reading("MH12AB1234", 0.9), Reading("MH12AB1Z34", 0.6), Reading("MH12AB7234", 0.5),
                Reading("MH12AB1234", 0.8), Reading("MH2AB1234", 0.99)]
    result = vote(readings)
    assert result.text == "MH12AB1234"
    assert 0 < result.confidence < 0.99


def test_vote_prefers_valid_readings_and_handles_nothing():
    assert vote([Reading("ZZZZ", 0.99), Reading("KA01AB1234", 0.4)]).text == "KA01AB1234"
    assert vote([]) is None


def test_plate_track_finishes_after_stable_reads():
    track = PlateTrack(1, Plate((0, 0, 10, 3), 0.9))
    for text in ("KA01AB1234", "KA01AB1234", "KA01AB1234"):
        assert not track.finished
        track.add_reading(Reading(text, 0.9), IMAGE, stable_reads_needed=3)
    assert track.finished


def test_gate_sides_with_margin():
    gate = Gate(GateConfig(line=((0, 0.5), (1, 0.5)), inside=(0.5, 1), margin=0.05), 100, 100)
    assert gate.side(50, 90) is True
    assert gate.side(50, 10) is False
    assert gate.side(50, 52) is None
    polygon = Gate(GateConfig(polygon=[(0, 0.5), (1, 0.5), (1, 1), (0, 1)], margin=0.0), 100, 100)
    assert polygon.side(50, 90) is True and polygon.side(50, 10) is False


def test_entry_then_exit_gives_one_event_each_and_a_dwell_time(tmp_path):
    gate = Gate(GateConfig(line=((0, 0.5), (1, 0.5)), inside=(0.5, 1), margin=0.02), 100, 100)  # anchor: bottom
    events = GateEvents(gate, "gate1", lost_frames=2, min_confidence=0.5, snapshot_dir=tmp_path)
    plate = PlateTrack(7, Plate((40, 0, 60, 5), 0.9), vehicle_id=3)
    for _ in range(3):
        plate.add_reading(Reading("KA01AB1234", 0.95), IMAGE[:5, :20], stable_reads_needed=3)

    out = []
    # In: down across the line, wobbling at the line (debounce); then out again 100 s later.
    for frame, y in enumerate([20, 30, 49, 51, 49, 52, 70, 80, 70, 40, 20]):
        timestamp = 1000.0 + frame + (100 if frame >= 8 else 0)
        car = Track(3, box=(30, y - 20, 70, y), type_votes=Counter(car=1))
        plate.last_frame = frame
        out += events.update(frame, timestamp, IMAGE, [car], [plate])
    out += events.close()

    assert [e["direction"] for e in out] == ["ENTRY", "EXIT"]
    assert all(e["plate"] == "KA01AB1234" and e["vehicle_type"] == "car" for e in out)
    assert out[1]["dwell_seconds"] == 103.0  # inside from frame 6 (y=70; y=52 is still in the margin) to outside at frame 9
    assert out[1]["entry_event_id"] == out[0]["event_id"] and out[1]["fuzzy_match"] is False
    assert (tmp_path / out[0]["plate_snapshot"]).is_file()  # stored relative to the snapshot folder
    assert out[0]["plate_snapshot"] and out[0]["vehicle_snapshot"]


def test_junk_plate_without_a_vehicle_makes_no_event(tmp_path):
    gate = Gate(GateConfig(line=((0, 0.5), (1, 0.5)), inside=(0.5, 1)), 100, 100)
    events = GateEvents(gate, "gate1", 2, 0.5, tmp_path)
    plate = PlateTrack(1, Plate((40, 10, 60, 15), 0.9))
    plate.add_reading(Reading("BUS297", 0.02), IMAGE, 3)
    out = []
    for frame, y in enumerate([10, 30, 70, 90]):
        plate.plate.box, plate.last_frame = (40, y, 60, y + 5), frame
        out += events.update(frame, 1000.0 + frame, IMAGE, [], [plate])
    assert out + events.close() == []


def test_plate_track_keeps_reading_while_not_confident():
    track = PlateTrack(1, Plate((0, 0, 10, 3), 0.9))
    for _ in range(4):
        track.add_reading(Reading("KA01AB1234", 0.7), IMAGE, stable_reads_needed=3, stable_confidence=0.9)
    assert not track.finished


def test_vehicle_driving_out_of_the_frame_bottom_is_not_a_second_crossing(tmp_path):
    gate = Gate(GateConfig(line=((0, 0.5), (1, 0.5)), inside=(0.5, 1)), 100, 100)
    events = GateEvents(gate, "gate1", 2, 0.5, tmp_path)
    out = []
    # The box grows towards the camera, then is cut off by the frame's bottom edge: its centre goes back up.
    for frame, (top, bottom) in enumerate([(20, 40), (30, 60), (40, 80), (50, 100), (35, 100), (20, 100)]):
        out += events.update(frame, 1000.0 + frame, IMAGE, [Track(1, box=(10, top, 90, bottom), type_votes=Counter(car=1))], [])
    assert [e["direction"] for e in out + events.close()] == ["ENTRY"]


def test_plate_that_leaves_before_its_vehicle_still_names_the_event(tmp_path):
    gate = Gate(GateConfig(line=((0, 0.5), (1, 0.5)), inside=(0.5, 1)), 100, 100)
    events = GateEvents(gate, "gate1", 2, 0.5, tmp_path)
    plate = PlateTrack(4, Plate((40, 30, 60, 35), 0.9), vehicle_id=1)
    plate.add_reading(Reading("KA02MN1826", 0.8), IMAGE, 3, 0.9)  # never stable: waits for the vehicle to leave
    out = []
    for frame, bottom in enumerate([30, 40, 70, 80, 90, 95, 95, 95, 95]):
        if frame < 3:
            plate.last_frame = frame  # the plate is out of view from frame 3
        out += events.update(frame, 1000.0 + frame, IMAGE, [Track(1, box=(10, bottom - 30, 90, bottom), type_votes=Counter(car=1))],
                             [plate] if frame < 3 else [])
    out += events.close()
    assert [(e["direction"], e["plate"]) for e in out] == [("ENTRY", "KA02MN1826")]


def test_plate_read_before_the_vehicle_crosses_still_names_the_event(tmp_path):
    gate = Gate(GateConfig(line=((0, 0.5), (1, 0.5)), inside=(0.5, 1)), 100, 100)
    events = GateEvents(gate, "gate1", 2, 0.5, tmp_path)
    plate = PlateTrack(4, Plate((40, 80, 60, 85), 0.9), vehicle_id=1)
    plate.add_reading(Reading("KA02MN1826", 0.8), IMAGE, 3, 0.9)
    out = []
    # Leaving: the plate is read close to the camera, then lost long before the vehicle crosses.
    for frame, bottom in enumerate([95, 95, 90, 85, 80, 75, 70, 65, 60, 40, 30]):
        if frame < 2:
            plate.last_frame = frame
        car = Track(1, box=(10, bottom - 30, 90, bottom), type_votes=Counter(car=1))
        out += events.update(frame, 1000.0 + frame, IMAGE, [car], [plate] if frame < 2 else [])
    out += events.close()
    assert [(e["direction"], e["plate"]) for e in out] == [("EXIT", "KA02MN1826")]


def test_vote_trusts_close_up_reads_over_far_away_ones():
    far = [Reading("KA02MN1828", 0.97)] * 3  # three small, confident but wrong reads
    near = [Reading("KA02MN1826", 0.9)] * 2  # two reads from a crop four times as wide
    assert vote(far + near).text == "KA02MN1828"  # by confidence alone
    assert vote(far + near, [40] * 3 + [160] * 2).text == "KA02MN1826"


def test_exit_with_a_misread_plate_closes_the_nearest_open_visit():
    book = VisitBook(max_distance=1)
    book.enter("a", "KA02MN1828", 100.0)
    book.enter("b", "KA02MM9091", 110.0)
    visit = book.leave("KA02MN1826", 160.0)
    assert (visit.entry_event_id, visit.dwell_seconds, visit.fuzzy_match) == ("a", 60.0, True)
    assert book.leave("KA02MM9091", 170.0).fuzzy_match is False
    assert book.leave("DL01AB0000", 180.0) is None  # nothing close enough


def test_exact_match_wins_over_fuzzy_and_fuzzy_can_be_turned_off():
    book = VisitBook(max_distance=1)
    book.enter("a", "KA02MN1828", 100.0)
    book.enter("b", "KA02MN1826", 90.0)
    assert book.leave("KA02MN1826", 150.0).entry_event_id == "b"
    strict = VisitBook(max_distance=0)
    strict.enter("a", "KA02MN1828", 100.0)
    assert strict.leave("KA02MN1826", 150.0) is None
