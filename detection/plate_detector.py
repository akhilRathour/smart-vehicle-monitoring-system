"""Finds number plates in a frame, whether or not their vehicle was detected."""

from dataclasses import dataclass

import numpy as np
from ultralytics import YOLO

from pipeline.config import PlateDetectorConfig, resolve_path

Box = tuple[int, int, int, int]
Region = tuple[float, float, float, float]  # x1, y1, x2, y2 as fractions of the frame
WHOLE_FRAME: Region = (0, 0, 1, 1)


@dataclass
class Plate:
    box: Box  # pixels in the full frame
    confidence: float


def is_plausible(box: Box, config: PlateDetectorConfig) -> bool:
    """Whether a box is wide enough to read and shaped like a one-line or two-line plate."""
    width, height = box[2] - box[0], box[3] - box[1]
    if width < config.min_width or height <= 0:
        return False
    ratio = width / height
    return any(low <= ratio <= high for low, high in (config.single_line_ratio, config.two_line_ratio))


def remove_duplicates(plates: list[Plate]) -> list[Plate]:
    """Keep the most confident of the boxes that cover the same plate."""
    kept: list[Plate] = []
    for plate in sorted(plates, key=lambda p: -p.confidence):
        if all(_shared_area(plate.box, other.box) <= 0.5 for other in kept):
            kept.append(plate)
    return kept


def _shared_area(a: Box, b: Box) -> float:
    """Overlap as a fraction of the smaller box, so a cut-off half of a plate counts as a duplicate."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def crop_plate(image: np.ndarray, box: tuple[float, ...]) -> np.ndarray:
    """Cut out a plate with a 5% margin. Training and live reading both use this, so crops look alike."""
    x1, y1, x2, y2 = box
    mx, my = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
    height, width = image.shape[:2]
    return image[int(max(0, y1 - my)) : int(min(height, y2 + my)), int(max(0, x1 - mx)) : int(min(width, x2 + mx))]


class PlateDetector:
    def __init__(self, config: PlateDetectorConfig, device: str):
        weights = resolve_path(config.weights)
        if not weights.exists():
            raise FileNotFoundError(f"{weights} not found. Train it with: python -m training.train_plate_detector")
        self._model = YOLO(weights)
        self._config = config
        self._predict_args = {
            "conf": config.confidence,
            "imgsz": config.image_size,
            "device": device,
            "nms": False,
            "verbose": False,
        }
        self.detect(np.zeros((720, 1280, 3), dtype=np.uint8), [])

    def detect(self, image: np.ndarray, vehicles: list[Box], region: Region = WHOLE_FRAME) -> list[Plate]:
        """Search the region as a whole, plus a close-up of each vehicle in it.

        The whole region catches plates of vehicles that are cut off or undetected.
        The close-ups catch plates too small to see at the whole region's scale.
        """
        height, width = image.shape[:2]
        left, top, right, bottom = (int(f * size) for f, size in zip(region, (width, height, width, height)))
        areas = [(left, top, right, bottom)]
        for x1, y1, x2, y2 in vehicles:
            area = (max(left, x1), max(top, y1), min(right, x2), min(bottom, y2))
            # Plates on distant vehicles are unreadable, so don't spend time on them.
            if area[2] - area[0] >= self._config.min_vehicle_width and area[3] > area[1]:
                areas.append(area)

        plates = []
        results = self._model.predict([image[y1:y2, x1:x2] for x1, y1, x2, y2 in areas], **self._predict_args)
        for (x, y, *_), result in zip(areas, results):
            boxes = result.boxes.cpu().numpy()
            for (x1, y1, x2, y2), confidence in zip(boxes.xyxy, boxes.conf):
                box = (int(x1) + x, int(y1) + y, int(x2) + x, int(y2) + y)
                if is_plausible(box, self._config):
                    plates.append(Plate(box, float(confidence)))
        return remove_duplicates(plates)
