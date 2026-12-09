"""Looks for the same photo in a test set and in training data, by image content, not by file name.

    python -m training.check_leakage

Two independent checks against every raw NPDS image (all Roboflow augmented copies included) and the
other training images:
  1. difference hash (64 bit) of the test image in all 8 flips/rotations; Hamming distance <= 6
     counts as the same photo (catches exact, resized, re-encoded, flipped and 90-degree-rotated copies)
  2. ResNet-50 (ImageNet) embedding, cosine similarity to the nearest training image; pairs above
     --review are saved side by side in outputs/leakage/ for a person to look at (catches crops,
     small rotations, colour and brightness changes)

Embeddings are cached in outputs/leakage/embeddings.npz.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torchvision

from pipeline.config import PROJECT_ROOT

DETECTION = PROJECT_ROOT / "data/plate_detection"
OUT = PROJECT_ROOT / "outputs/leakage"


def list_file(name: str) -> list[Path]:
    lines = (DETECTION / f"{name}.txt").read_text().split()
    return [(DETECTION / line).resolve() for line in lines]


def read(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), np.uint8)  # handles spaces and non-ASCII paths on Windows
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def dhash(image: np.ndarray) -> int:
    gray = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (gray[:, 1:] > gray[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def dihedral(image: np.ndarray) -> list[np.ndarray]:
    out = []
    for flipped in (image, cv2.flip(image, 1)):
        for k in range(4):
            out.append(np.ascontiguousarray(np.rot90(flipped, k)))
    return out


class Embedder:
    def __init__(self, device: str):
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        try:
            model = torchvision.models.resnet50(weights=weights)
        except Exception:  # older cache name
            model = torchvision.models.resnet50()
            model.load_state_dict(torch.load(Path(torch.hub.get_dir()) / "checkpoints/resnet50-11ad3fa6.pth"))
        model.fc = torch.nn.Identity()
        self.model = model.eval().to(device).half() if device != "cpu" else model.eval()
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        batch = np.stack([cv2.resize(cv2.cvtColor(i, cv2.COLOR_BGR2RGB), (224, 224), interpolation=cv2.INTER_AREA)
                          for i in images])
        x = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2).float() / 255
        x = (x - self.mean) / self.std
        if self.device != "cpu":
            x = x.half()
        features = self.model(x).float()
        return torch.nn.functional.normalize(features, dim=1).cpu().numpy()


def describe(paths: list[Path], embedder: Embedder, cache: dict, batch: int = 64) -> tuple[np.ndarray, list[int]]:
    """Embeddings and hashes, cached by path."""
    todo = [p for p in paths if str(p) not in cache]
    for start in range(0, len(todo), batch):
        chunk = [(p, read(p)) for p in todo[start : start + batch]]
        chunk = [(p, i) for p, i in chunk if i is not None]
        for (path, image), vector in zip(chunk, embedder([i for _, i in chunk])):
            cache[str(path)] = (vector, dhash(image))
        print(f"\r  embedded {min(start + batch, len(todo))}/{len(todo)}", end="", flush=True)
    if todo:
        print()
    kept = [p for p in paths if str(p) in cache]
    return np.stack([cache[str(p)][0] for p in kept]), [cache[str(p)][1] for p in kept], kept


def hamming(a: int, b: np.ndarray) -> np.ndarray:
    x = np.bitwise_xor(b, np.uint64(a))
    return np.array([bin(int(v)).count("1") for v in x])


def side_by_side(a: Path, b: Path, label: str, target: Path) -> None:
    images = [read(a), read(b)]
    images = [cv2.resize(i, (320, round(i.shape[0] * 320 / i.shape[1]))) for i in images]
    height = max(i.shape[0] for i in images)
    images = [cv2.copyMakeBorder(i, 0, height - i.shape[0], 0, 4, cv2.BORDER_CONSTANT) for i in images]
    canvas = cv2.hconcat(images)
    cv2.putText(canvas, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imencode(".jpg", canvas)[1].tofile(str(target))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hash-distance", type=int, default=6)
    parser.add_argument("--review", type=float, default=0.90, help="save pairs at or above this cosine similarity")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    embedder = Embedder(device)
    cache_file = OUT / "embeddings.npz"
    cache = {}
    if cache_file.exists():
        stored = np.load(cache_file, allow_pickle=True)
        cache = {k: (v, int(h)) for k, v, h in zip(stored["paths"], stored["vectors"], stored["hashes"])}

    raw_npds = sorted(p for p in (PROJECT_ROOT / "data/raw/npds").rglob("*.jpg"))
    split_files = {name: list_file(name) for name in ("train", "val", "test_indian_vehicles", "test_witvix_trucks")}
    indian_train = [p for p in split_files["train"] + split_files["val"] if p.name.startswith("indian_vehicles")]
    references = {"NPDS (all raw copies)": raw_npds, "indian_vehicles train+val": indian_train}
    tests = {"indian_vehicles test": split_files["test_indian_vehicles"],
             "witvix_trucks test": split_files["test_witvix_trucks"]}

    described = {}
    for name, paths in {**references, **tests}.items():
        print(name, len(paths))
        described[name] = describe(paths, embedder, cache)
    np.savez(cache_file, paths=np.array(list(cache)), vectors=np.stack([v for v, _ in cache.values()]),
             hashes=np.array([h for _, h in cache.values()], dtype=np.uint64))

    report = []
    for test_name, (test_vectors, _, test_paths) in ((n, described[n]) for n in tests):
        for ref_name, (ref_vectors, ref_hashes, ref_paths) in ((n, described[n]) for n in references):
            ref_hash_array = np.array(ref_hashes, dtype=np.uint64)
            similarity = test_vectors @ ref_vectors.T
            nearest = similarity.argmax(1)
            best = similarity.max(1)
            hash_hits, review = [], []
            for i, path in enumerate(test_paths):
                image = read(path)
                distances = min(hamming(dhash(v), ref_hash_array).min() for v in dihedral(image))
                if distances <= args.hash_distance:
                    hash_hits.append(path.name)
                if best[i] >= args.review:
                    review.append((float(best[i]), path, ref_paths[nearest[i]]))
            review.sort(key=lambda r: -r[0])
            folder = OUT / f"{test_name} vs {ref_name}".replace(" ", "_").replace("(", "").replace(")", "").replace("+", "_")
            folder.mkdir(exist_ok=True)
            for score, a, b in review[:40]:
                side_by_side(a, b, f"cos {score:.3f}", folder / f"{score:.3f}_{a.stem}__{b.stem}.jpg")
            report.append({
                "test": test_name, "test_images": len(test_paths), "reference": ref_name, "reference_images": len(ref_paths),
                "hash_matches": len(hash_hits), "hash_match_files": hash_hits[:20],
                "nearest_cosine_max": round(float(best.max()), 3), "nearest_cosine_median": round(float(np.median(best)), 3),
                f"pairs_cosine_ge_{args.review}": len(review), "pairs_saved_to": str(folder.relative_to(PROJECT_ROOT)),
            })
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
