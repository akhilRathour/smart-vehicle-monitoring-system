"""Builds the plate-detection and plate-reading datasets from config/training.yaml.

Output:
    data/plate_detection/   images/, labels/, train.txt, val.txt, test_<source>.txt, data.yaml
    data/plate_ocr/         images/, labels.csv (file, text, layout, source, split)
"""

import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from detection.plate_detector import crop_plate
from ocr.plate_format import is_valid
from pipeline.config import PROJECT_ROOT, resolve_path
from training.data_sources import READERS, Sample
from training.splits import assign_splits
from training.synthetic_plates import degrade, draw_plate, random_plate

DETECTION_DIR = PROJECT_ROOT / "data" / "plate_detection"
OCR_DIR = PROJECT_ROOT / "data" / "plate_ocr"
COCO_VEHICLES = [2, 3, 5, 7]
# In the labelled data this width/height ratio separates one-line from two-line plates without errors.
TWO_LINE_MAX_RATIO = 2.4
MIN_PLATE_HEIGHT = 12  # pixels; smaller text can't be read by a person either


def keep_upright_copies(samples: list[Sample], copies: int) -> list[Sample]:
    """Of each photo's augmented copies, keep those where a vehicle is most clearly recognisable.

    The vehicle detector was trained on normal photos, so its confidence drops when the
    vehicle is upside down or on its side.
    """
    model = YOLO(resolve_path("models/yolo26n.pt"))
    scores = []
    for start in range(0, len(samples), 32):
        batch = samples[start : start + 32]
        results = model.predict(
            [str(s.image) for s in batch], classes=COCO_VEHICLES, conf=0.05, imgsz=416, verbose=False
        )
        for sample, result in zip(batch, results):
            boxes = result.boxes.cpu().numpy()
            score = 0.0
            for plate in sample.plates:
                x, y = (plate.box[0] + plate.box[2]) / 2, (plate.box[1] + plate.box[3]) / 2
                inside = (boxes.xyxy[:, :2] < (x, y)).all(1) & (boxes.xyxy[:, 2:] > (x, y)).all(1)
                score = max(score, float(boxes.conf[inside].max(initial=0)))
            scores.append(score)
        if start % 3200 == 0:
            print(f"  checked {start}/{len(samples)} copies")

    by_photo = defaultdict(list)
    for sample, score in zip(samples, scores):
        by_photo[min(sample.groups)].append((score, sample))
    kept = []
    for group in by_photo.values():
        group.sort(key=lambda pair: -pair[0])
        # Always keep the best copy; keep others only if the vehicle is clearly recognisable.
        kept += [s for i, (score, s) in enumerate(group[:copies]) if i == 0 or score >= 0.5]
    return kept


class DetectionWriter:
    def __init__(self):
        self.lists: dict[str, list[str]] = defaultdict(list)
        for name in ("images", "labels"):
            (DETECTION_DIR / name).mkdir(parents=True)

    def add(self, name: str, image: np.ndarray, sample: Sample, list_name: str) -> None:
        height, width = image.shape[:2]
        lines = []
        for plate in sample.plates:
            x1, x2 = (min(max(v, 0), width) / width for v in (plate.box[0], plate.box[2]))
            y1, y2 = (min(max(v, 0), height) / height for v in (plate.box[1], plate.box[3]))
            if x2 > x1 and y2 > y1:
                lines.append(f"0 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}")
        cv2.imwrite(str(DETECTION_DIR / "images" / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (DETECTION_DIR / "labels" / f"{name}.txt").write_text("\n".join(lines))
        self.lists[list_name].append(f"./images/{name}.jpg")

    def finish(self) -> None:
        for name, images in self.lists.items():
            (DETECTION_DIR / f"{name}.txt").write_text("\n".join(images))
        data = {"path": str(DETECTION_DIR), "train": "train.txt", "val": "val.txt", "names": {0: "plate"}}
        (DETECTION_DIR / "data.yaml").write_text(yaml.safe_dump(data))


class OcrWriter:
    def __init__(self):
        self.rows: list[dict] = []
        (OCR_DIR / "images").mkdir(parents=True)

    def add(self, crop: np.ndarray, text: str, layout: str, source: str, split: str) -> None:
        file = f"{source}_{len(self.rows):05d}.png"
        cv2.imwrite(str(OCR_DIR / "images" / file), crop)
        self.rows.append({"file": file, "text": text, "layout": layout, "source": source, "split": split})

    def finish(self) -> None:
        with (OCR_DIR / "labels.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["file", "text", "layout", "source", "split"])
            writer.writeheader()
            writer.writerows(self.rows)


def add_synthetic(config: dict, writer: OcrWriter) -> None:
    rng = random.Random(0)
    fonts = sorted((PROJECT_ROOT / "data" / "fonts").glob("*.ttf"))
    if not fonts:
        raise SystemExit("no fonts found. Run: python scripts/download_assets.py")
    for name, count in config.items():
        kind, layout = name.split("_", 1)
        for _ in range(count):
            groups = random_plate(rng, bharat=kind == "bharat")
            image = degrade(draw_plate(groups, layout == "two_line", fonts, rng), rng)
            writer.add(image, "".join(groups), layout, "synthetic", "train")


def main() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "config" / "training.yaml").read_text(encoding="utf-8"))
    for folder in (DETECTION_DIR, OCR_DIR):
        if folder.exists():
            shutil.rmtree(folder)  # generated by this script, safe to rebuild
    detection, ocr = DetectionWriter(), OcrWriter()

    loaded: list[tuple[str, dict, Sample]] = []
    for name, source in config["sources"].items():
        root = resolve_path(source["path"])
        if not root.exists():
            print(f"{name}: skipped, {source['path']} does not exist")
            continue
        ignored = set(source.get("ignore_plates", []))
        samples = [s for s in READERS[source["format"]](root) if s.plates and not s.groups & ignored]
        print(f"{name}: {len(samples)} images")
        if copies := source.get("augmented_copies"):
            samples = keep_upright_copies(samples, copies)
            print(f"{name}: kept {len(samples)} upright images")
        loaded += [(name, source, sample) for sample in samples]

    # Splitting all sources together keeps a plate that appears in two of them in one split.
    splits = assign_splits([sample for *_, sample in loaded])
    dropped = Counter()
    for index, ((name, source, sample), split) in enumerate(zip(loaded, splits)):
        image = cv2.imread(str(sample.image))
        if image is None:
            dropped[f"{name}: unreadable image"] += 1
            continue

        use = source["detection"]
        if use != "none":
            target = "test" if use == "test" else "train" if use == "train" and split == "test" else split
            detection.add(f"{name}_{index:05d}", image, sample, f"test_{name}" if target == "test" else target)

        use = source["ocr"]
        if use == "none":
            continue
        for plate in sample.plates:
            if not plate.text:
                continue
            crop = crop_plate(image, plate.box)
            if not is_valid(plate.text):
                dropped[f"{name}: text is not a standard plate"] += 1
            elif crop.shape[0] < MIN_PLATE_HEIGHT or crop.shape[1] < MIN_PLATE_HEIGHT:
                dropped[f"{name}: plate too small"] += 1
            else:
                ratio = (plate.box[2] - plate.box[0]) / (plate.box[3] - plate.box[1])
                layout = "two_line" if ratio < TWO_LINE_MAX_RATIO else "single_line"
                ocr.add(crop, plate.text, layout, name, "test" if use == "test" else split)

    add_synthetic(config["synthetic"], ocr)
    detection.finish()
    ocr.finish()

    print("\nPlate detection images")
    for name, images in sorted(detection.lists.items()):
        print(f"  {name:<24}{len(images)}")
    print("Plate reading crops (source, layout, split)")
    for key, count in sorted(Counter((r["source"], r["layout"], r["split"]) for r in ocr.rows).items()):
        print(f"  {' / '.join(key):<44}{count}")
    print("Dropped plate labels")
    for reason, count in dropped.most_common():
        print(f"  {reason:<44}{count}")


if __name__ == "__main__":
    main()
