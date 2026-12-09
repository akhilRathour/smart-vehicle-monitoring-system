"""Reads plate datasets in different formats into one common form."""

import csv
import json
import re
import xml.etree.ElementTree as ElementTree
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from ocr.plate_format import normalize

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class PlateBox:
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels
    text: str | None = None


@dataclass
class Sample:
    image: Path
    plates: list[PlateBox]
    groups: set[str] = field(default_factory=set)  # samples sharing any group stay in one split


def read_coco(root: Path) -> Iterator[Sample]:
    """A Roboflow COCO export. Its augmented copies share the name before ".rf."."""
    for annotations in sorted(root.rglob("*_annotations.coco.json")):
        data = json.loads(annotations.read_text(encoding="utf-8"))
        plates = defaultdict(list)
        for item in data["annotations"]:
            x, y, width, height = item["bbox"]
            plates[item["image_id"]].append(PlateBox((x, y, x + width, y + height)))
        for image in data["images"]:
            name = image["file_name"]
            yield Sample(annotations.parent / name, plates[image["id"]], {re.sub(r"\.rf\..*", "", name)})


def read_voc(root: Path) -> Iterator[Sample]:
    """Pascal VOC files where each object's name is the plate text."""
    for annotation in sorted(root.rglob("*.xml")):
        images = [p for p in annotation.parent.glob(f"{glob_escape(annotation.stem)}.*") if is_image(p)]
        if not images:
            continue
        plates = []
        for item in ElementTree.parse(annotation).iter("object"):
            box = tuple(float(item.findtext(f"bndbox/{side}")) for side in ("xmin", "ymin", "xmax", "ymax"))
            plates.append(PlateBox(box, normalize(item.findtext("name") or "")))
        yield Sample(images[0], plates, {p.text for p in plates if p.text})


def read_yolo(root: Path) -> Iterator[Sample]:
    """A YOLO export (images/ and labels/ folders), e.g. from Roboflow or CVAT.

    If plates.csv exists it is used instead of the label files. Its columns are:
    image, x_min, y_min, x_max, y_max, plate_text
    """
    table = root / "plates.csv"
    rows = defaultdict(list)
    if table.exists():
        with table.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                box = tuple(float(row[side]) for side in ("x_min", "y_min", "x_max", "y_max"))
                rows[row["image"]].append(PlateBox(box, normalize(row["plate_text"])))

    for image in sorted(p for p in root.rglob("*") if is_image(p) and p.parent.name == "images"):
        if table.exists():
            plates = rows[image.name]
        else:
            label = image.parent.parent / "labels" / f"{image.stem}.txt"
            plates = _read_yolo_labels(label, image) if label.exists() else []
        yield Sample(image, plates, {p.text for p in plates if p.text} or {image.stem})


def _read_yolo_labels(label: Path, image: Path) -> list[PlateBox]:
    height, width = cv2.imread(str(image)).shape[:2]
    plates = []
    for line in label.read_text().splitlines():
        if not line.strip():
            continue
        cx, cy, w, h = (float(value) for value in line.split()[1:5])
        plates.append(
            PlateBox(((cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height))
        )
    return plates


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_SUFFIXES


def glob_escape(name: str) -> str:
    return re.sub(r"([\[\]*?])", r"[\1]", name)


READERS = {"coco": read_coco, "voc": read_voc, "yolo": read_yolo}
