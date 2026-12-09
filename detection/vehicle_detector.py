"""Finds vehicles in a frame with a YOLO model."""

from dataclasses import dataclass

import numpy as np
import torch
from ultralytics import YOLO

from pipeline.config import DetectorConfig, resolve_path


@dataclass
class Detection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in pixels
    vehicle_type: str
    confidence: float


class VehicleDetector:
    def __init__(self, config: DetectorConfig, min_confidence: float | None = None):
        """min_confidence replaces config.confidence; the tracker also needs the weaker detections."""
        model_config = config.models[config.active]
        weights = resolve_path(model_config.weights)
        if not weights.exists():
            raise FileNotFoundError(f"{weights} not found. Run: python scripts/download_assets.py")

        self._model = YOLO(weights)
        ids = {name: class_id for class_id, name in self._model.names.items()}
        unknown = set(model_config.class_map) - set(ids)
        if unknown:
            raise ValueError(f"class_map names not in model '{config.active}': {sorted(unknown)}")
        self._types = {ids[name]: vehicle for name, vehicle in model_config.class_map.items()}

        self.device = config.device
        if self.device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._predict_args = {
            "conf": config.confidence if min_confidence is None else min_confidence,
            "imgsz": config.image_size,
            "classes": list(self._types),
            "device": self.device,
            # False selects YOLO26's NMS-free head. Models without one (YOLO11) still use NMS.
            "nms": False,
            # One vehicle must not be reported twice as, say, "SUV" and "MUV".
            "agnostic_nms": True,
            "verbose": False,
        }
        # The first prediction includes one-off setup; do it now so it doesn't delay a real frame.
        self.detect(np.zeros((720, 1280, 3), dtype=np.uint8))

    def detect(self, image: np.ndarray) -> list[Detection]:
        boxes = self._model.predict(image, **self._predict_args)[0].boxes.cpu().numpy()
        return [
            Detection(tuple(int(v) for v in xyxy), self._types[int(class_id)], float(confidence))
            for xyxy, class_id, confidence in zip(boxes.xyxy, boxes.cls, boxes.conf)
        ]
