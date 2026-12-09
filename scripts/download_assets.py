"""Downloads the sample videos and detector weights, checking each file's hash.

Usage: python scripts/download_assets.py
"""

import hashlib
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMONS = "https://upload.wikimedia.org/wikipedia/commons"
UVH26 = "https://huggingface.co/iisc-aim/UVH-26/resolve/4a22412775adb6f97f22735647afee976b4638a0"
FONTS = "https://raw.githubusercontent.com/google/fonts/8f363c2f457968a5b82a0b9f79ef333b6dcc9a23/ofl"
ULTRALYTICS = "https://github.com/ultralytics/assets/releases/download/v8.4.0"

# (destination, URL, hash). A .pt file can run code when loaded, so a hash mismatch is fatal.
ASSETS = [
    (
        "data/videos/bangalore_junction_01.ogg",
        f"{COMMONS}/1/1e/Banashankari_traffic_circle%2C_Banashankari%2C_Bangalore_%282024%29_01.ogg",
        "sha1:055cacb37abe22de76d886cc3e9e5b07d2c01872",
    ),
    (
        "data/videos/bangalore_junction_02.ogg",
        f"{COMMONS}/7/7f/Banashankari_traffic_circle%2C_Banashankari%2C_Bangalore_%282024%29_02.ogg",
        "sha1:0d087beaa37737afef06a03be54f66845df88ba4",
    ),
    (
        "models/yolo11s_uvh26.pt",
        f"{UVH26}/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt",
        "sha256:12dbeb8f6fa207d19446fa652fc4313359fbec267027c8c01641004dcf1d0150",
    ),
    ("models/yolo26s.pt", f"{ULTRALYTICS}/yolo26s.pt", "sha256:646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"),
    ("models/yolo26n.pt", f"{ULTRALYTICS}/yolo26n.pt", "sha256:9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"),
    # Fonts for synthetic plates (SIL Open Font License).
    (
        "data/fonts/BarlowSemiCondensed-SemiBold.ttf",
        f"{FONTS}/barlowsemicondensed/BarlowSemiCondensed-SemiBold.ttf",
        "sha256:bd299f4bc5b44d30be8d42e9bad3a5df7d66af1cd55d0ed72a8b8916360a1424",
    ),
    (
        "data/fonts/SairaCondensed-SemiBold.ttf",
        f"{FONTS}/sairacondensed/SairaCondensed-SemiBold.ttf",
        "sha256:30f8ed4d078211003a9715c80c51ce031bab5c9a17e8771182e4c4599205634b",
    ),
    (
        "data/fonts/IBMPlexSansCondensed-SemiBold.ttf",
        f"{FONTS}/ibmplexsanscondensed/IBMPlexSansCondensed-SemiBold.ttf",
        "sha256:a081ca60548aea14100757a2d6fe71ca60fd90ebce779c9a8ae5a0c8fb4526d4",
    ),
    (
        "data/fonts/Rajdhani-Bold.ttf",
        f"{FONTS}/rajdhani/Rajdhani-Bold.ttf",
        "sha256:691470dd3286a14e9677940d0bf75796179841ba5215cbda1a2c8910a3226afd",
    ),
]


def matches(path: Path, expected: str) -> bool:
    algorithm, digest = expected.split(":")
    with path.open("rb") as file:
        return hashlib.file_digest(file, algorithm).hexdigest() == digest


def download(destination: str, url: str, expected: str) -> None:
    path = ROOT / destination
    if path.exists() and matches(path, expected):
        print(f"ok        {destination}")
        return
    print(f"download  {destination}")
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 asset-downloader"})
    with urllib.request.urlopen(request, timeout=60) as response, partial.open("wb") as file:
        while chunk := response.read(1 << 20):
            file.write(chunk)
    if not matches(partial, expected):
        partial.unlink()
        raise SystemExit(f"hash mismatch for {destination}; the file was deleted")
    partial.replace(path)


if __name__ == "__main__":
    for asset in ASSETS:
        download(*asset)
