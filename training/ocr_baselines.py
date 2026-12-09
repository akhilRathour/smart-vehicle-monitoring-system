"""Reads every real validation and test plate with EasyOCR and PaddleOCR.

These packages replace the project's OpenCV, so run this from its own environment (see README):
    .venv-ocr-baselines\\Scripts\\python -m training.ocr_baselines

Each reader runs in two modes: "full" lets it find the text itself, "lines" gives it one line at a time.
Writes outputs/ocr/<reader>_<mode>.csv. Score them with: python -m training.evaluate_ocr
"""

import csv
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from ocr.plate_format import normalize

ROOT = Path(__file__).resolve().parent.parent
OCR_DIR = ROOT / "data" / "plate_ocr"
OUTPUT = ROOT / "outputs" / "ocr"
TWO_LINE_MAX_RATIO = 2.4  # width / height, as in prepare_data
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

Word = tuple[float, float, float, str]  # left, centre height, height, text


def enlarge(image: np.ndarray, width: int = 320) -> np.ndarray:
    """Both readers do badly on tiny text."""
    scale = max(1.0, width / image.shape[1])
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def split_lines(image: np.ndarray) -> list[np.ndarray]:
    height, width = image.shape[:2]
    if width / height >= TWO_LINE_MAX_RATIO:
        return [image]
    overlap = int(0.04 * height)
    return [image[: height // 2 + overlap], image[height // 2 - overlap :]]


def join_words(words: list[Word]) -> str:
    """Join detected words top to bottom, then left to right, without the "IND" emblem text."""
    words = sorted((w for w in words if normalize(w[3]) not in ("IND", "")), key=lambda w: w[1])
    rows: list[list[Word]] = []
    for word in words:
        if rows and word[1] - rows[-1][0][1] < 0.5 * word[2]:
            rows[-1].append(word)
        else:
            rows.append([word])
    return normalize("".join(w[3] for row in rows for w in sorted(row)))


def easyocr_readers() -> dict[str, Callable[[np.ndarray], str]]:
    import easyocr

    reader = easyocr.Reader(["en"], verbose=False)

    def full(image: np.ndarray) -> str:
        words = []
        for polygon, text, _ in reader.readtext(enlarge(image), allowlist=ALPHABET):
            x, y = np.array(polygon).T
            words.append((x.min(), y.mean(), np.ptp(y), text))
        return join_words(words)

    def lines(image: np.ndarray) -> str:
        text = ""
        for line in map(enlarge, split_lines(image)):
            grey = cv2.cvtColor(line, cv2.COLOR_BGR2GRAY)
            text += reader.recognize(grey, allowlist=ALPHABET, detail=0)[0]
        return normalize(text)

    return {"easyocr_full": full, "easyocr_lines": lines}


def paddleocr_readers() -> dict[str, Callable[[np.ndarray], str]]:
    from paddleocr import PaddleOCR, TextRecognition

    # oneDNN fails on Windows with this PaddlePaddle version.
    pipeline = PaddleOCR(
        lang="en",
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        enable_mkldnn=False,
    )
    recognizer = TextRecognition(model_name="en_PP-OCRv5_mobile_rec", enable_mkldnn=False)

    def full(image: np.ndarray) -> str:
        result = pipeline.predict(enlarge(image))[0]
        words = []
        for (x1, y1, _, y2), text in zip(result["rec_boxes"], result["rec_texts"]):
            words.append((float(x1), float(y1 + y2) / 2, float(y2 - y1), text))
        return join_words(words)

    def lines(image: np.ndarray) -> str:
        return normalize("".join(r["rec_text"] for r in recognizer.predict([enlarge(x) for x in split_lines(image)])))

    return {"paddleocr_full": full, "paddleocr_lines": lines}


def main() -> None:
    with (OCR_DIR / "labels.csv").open(encoding="utf-8") as file:
        files = [row["file"] for row in csv.DictReader(file) if row["split"] in ("val", "test")]
    images = [cv2.imread(str(OCR_DIR / "images" / name)) for name in files]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for load in (easyocr_readers, paddleocr_readers):
        for name, read in load().items():
            read(images[0])  # setup time is not reading time
            with (OUTPUT / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(["file", "text", "ms"])
                for image_name, image in zip(files, images):
                    start = time.perf_counter()
                    text = read(image)
                    writer.writerow([image_name, text, f"{1000 * (time.perf_counter() - start):.1f}"])
            print(f"{name}: read {len(files)} plates", flush=True)


if __name__ == "__main__":
    main()
