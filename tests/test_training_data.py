from pathlib import Path

import cv2
import numpy as np
import pytest

from ocr.plate_format import is_valid, normalize
from training.data_sources import Sample, read_yolo
from training.splits import assign_splits


def sample(*groups):
    return Sample(Path("x.jpg"), [], set(groups))


def test_samples_sharing_a_plate_never_cross_splits():
    samples = [sample(f"P{i}") for i in range(500)]
    linked = [sample(f"P{i}", f"P{i + 1}") for i in range(0, 500, 2)]
    splits = assign_splits(samples + linked)
    for i in range(0, 500, 2):
        assert splits[i] == splits[i + 1] == splits[500 + i // 2]
    assert 0.65 < splits.count("train") / len(splits) < 0.85


def test_adding_data_does_not_move_existing_samples():
    old = [sample(f"P{i}") for i in range(100)]
    assert assign_splits(old + [sample("NEW")])[:100] == assign_splits(old)


@pytest.mark.parametrize("text", ["HR 26 AB 1234", "dl-8c-af-5031", "22 BH 1234 AA", "MH 04 1234"])
def test_valid_plates(text):
    assert is_valid(normalize(text))


@pytest.mark.parametrize("text", ["TERRANO", "XX26AB1234", "MH4705851", "22BH1234IO", "HR26AB123"])
def test_invalid_plates(text):
    assert not is_valid(text)


def test_own_footage_is_read_with_and_without_plate_text(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "a.jpg"), np.zeros((100, 200, 3), np.uint8))
    (tmp_path / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.1\n")
    [item] = read_yolo(tmp_path)
    assert item.plates[0].box == pytest.approx((80, 45, 120, 55))
    assert item.plates[0].text is None

    (tmp_path / "plates.csv").write_text("image,x_min,y_min,x_max,y_max,plate_text\na.jpg,1,2,3,4,HR 26 AB 1234\n")
    [item] = read_yolo(tmp_path)
    assert (item.plates[0].box, item.plates[0].text) == ((1, 2, 3, 4), "HR26AB1234")
