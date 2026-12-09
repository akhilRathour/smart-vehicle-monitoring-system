from ocr.plate_reader import FIRST_CHARACTER, PAD, decode, encode
from ocr.plate_format import edit_distance
from training.evaluate_ocr import score


def test_plate_text_survives_encoding():
    assert decode(encode("HR26AB1234") + [PAD, PAD]) == "HR26AB1234"
    assert min(encode("0")[:-1]) == FIRST_CHARACTER


def test_scores():
    assert edit_distance("HR26AB1234", "HR26A81234") == 1
    assert edit_distance("", "ABC") == 3
    cer, accuracy = score([("AB12", "AB12"), ("AB1", "AB12")])
    assert (cer, accuracy) == (1 / 8, 0.5)
