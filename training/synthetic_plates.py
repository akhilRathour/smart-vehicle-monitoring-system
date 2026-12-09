"""Draws realistic Indian number plates for formats that are rare in the real data.

They are used for training only. Validation and test sets contain real plates.
"""

import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ocr.plate_format import STATE_CODES

SERIES_LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ"  # Indian series skip I and O
# (background, text, how common): private, commercial, electric private, rental
STYLES = [
    ((238, 238, 235), (20, 20, 20), 60),
    ((245, 190, 20), (20, 20, 20), 30),
    ((30, 140, 70), (240, 240, 240), 6),
    ((25, 25, 25), (245, 195, 30), 4),
]


def _letters(rng: random.Random, count: int) -> str:
    return "".join(rng.choice(SERIES_LETTERS) for _ in range(count))


def random_plate(rng: random.Random, bharat: bool) -> list[str]:
    """Return the plate's groups, e.g. ["HR", "26", "AB", "1234"]."""
    number = f"{rng.randint(1, 9999):04d}"
    if bharat:
        return [f"{rng.randint(21, 26)}", "BH", number, _letters(rng, rng.choice([1, 2, 2]))]
    return [rng.choice(STATE_CODES), f"{rng.randint(1, 99):02d}", _letters(rng, rng.choice([1, 2, 2, 2])), number]


def draw_plate(groups: list[str], two_line: bool, fonts: list[Path], rng: random.Random) -> np.ndarray:
    """Draw a clean plate as a BGR image."""
    # BH plates are for private vehicles only.
    styles = [STYLES[0], STYLES[2]] if "BH" in groups else STYLES
    background, ink, _ = rng.choices(styles, weights=[s[2] for s in styles])[0]
    separator = rng.choice(["", " ", " "])
    lines = [separator.join(groups[:2]), separator.join(groups[2:])] if two_line else [separator.join(groups)]
    font = ImageFont.truetype(str(rng.choice(fonts)), 110)

    boxes = [font.getbbox(line) for line in lines]
    strip = 46 if rng.random() < 0.6 else 0  # blue "IND" strip
    margin = rng.randint(14, 34)
    line_height = max(b[3] - b[1] for b in boxes) + 18
    width = max(b[2] - b[0] for b in boxes) + 2 * margin + strip
    height = line_height * len(lines) + 2 * margin - 18

    image = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(image)
    if strip:
        draw.rectangle((0, 0, strip, height), fill=(35, 65, 150) if rng.random() < 0.5 else background)
        small = ImageFont.truetype(str(fonts[0]), 22)
        draw.text((6, height - 34), "IND", font=small, fill=(90, 130, 220))
    for i, (line, box) in enumerate(zip(lines, boxes)):
        x = strip + (width - strip - (box[2] - box[0])) // 2 - box[0]
        draw.text((x, margin + i * line_height - box[1]), line, font=font, fill=ink)
    draw.rectangle((0, 0, width - 1, height - 1), outline=ink, width=rng.choice([0, 3, 5]))
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def degrade(image: np.ndarray, rng: random.Random) -> np.ndarray:
    """Make a clean plate look like a CCTV crop: angle, size, blur, light, noise, compression."""
    height, width = image.shape[:2]
    pad = int(0.12 * height)
    grey = rng.randint(20, 170)
    backdrop = tuple(grey + rng.randint(-15, 15) for _ in range(3))
    image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=backdrop)
    height, width = image.shape[:2]

    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    shift = np.float32([[rng.uniform(-0.04, 0.04) * width, rng.uniform(-0.11, 0.11) * height] for _ in range(4)])
    matrix = cv2.getPerspectiveTransform(corners, corners + shift)
    image = cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)

    target_height = rng.randint(24, 90) * (1.6 if width / height < 2.4 else 1.0)
    scale = target_height / height
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    if rng.random() < 0.4:  # motion blur
        size = rng.choice([3, 3, 5])
        kernel = np.zeros((size, size), np.float32)
        kernel[size // 2] = 1 / size
        image = cv2.filter2D(image, -1, kernel)
    if rng.random() < 0.5:
        image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.3, 1.1))

    light = rng.uniform(0.25, 0.6) if rng.random() < 0.3 else rng.uniform(0.7, 1.15)  # 30% night
    noise = np.random.default_rng(rng.getrandbits(32)).normal(0, rng.uniform(1, 9), image.shape)
    image = np.clip(image * light + noise, 0, 255).astype(np.uint8)
    _, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(35, 90)])
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
