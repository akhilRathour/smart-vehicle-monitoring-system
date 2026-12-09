"""Draws tracked vehicles and their plates on a frame."""

import cv2
import numpy as np

from pipeline.config import GateConfig
from tracking.plate_tracker import PlateTrack
from tracking.vehicle_tracker import Track

COLORS = {  # BGR
    "car": (80, 200, 80),
    "bike": (230, 160, 40),
    "bus": (60, 60, 230),
    "truck": (200, 80, 200),
    "auto-rickshaw": (30, 200, 240),
}


def draw_tracks(image: np.ndarray, tracks: list[Track]) -> None:
    for track in tracks:
        x1, y1, x2, y2 = track.box
        color = COLORS[track.vehicle_type]
        label = f"#{track.id} {track.vehicle_type}"
        (width, height), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        top = max(y1, height + 8)  # keep the label visible for boxes touching the top edge
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(image, (x1, top - height - 8), (x1 + width + 6, top), color, -1)
        cv2.putText(image, label, (x1 + 3, top - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)


def draw_gate(image: np.ndarray, gate: GateConfig) -> None:
    height, width = image.shape[:2]
    points = gate.line if gate.line is not None else gate.polygon
    pixels = np.array([(x * width, y * height) for x, y in points], dtype=np.int32)
    cv2.polylines(image, [pixels], gate.polygon is not None, (0, 0, 255), 2)
    if gate.inside is not None:
        x, y = int(gate.inside[0] * width), int(gate.inside[1] * height)
        cv2.putText(image, "inside", (x - 30, min(y, height - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def draw_plates(image: np.ndarray, plates: list[PlateTrack]) -> None:
    """White: belongs to a vehicle. Yellow: no vehicle detected around it."""
    for track in plates:
        x1, y1, x2, y2 = track.plate.box
        color = (0, 255, 255) if track.vehicle_id is None else (255, 255, 255)
        label = track.result.text if track.result else f"P{track.id}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, y2 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
