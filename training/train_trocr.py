"""Fine-tunes TrOCR to read Indian plates.

Usage:
    python -m training.train_trocr                  train, then read the validation and test plates
    python -m training.train_trocr --evaluate       only read them with the saved model
    python -m training.train_trocr --pretrained     read them with the original TrOCR, for comparison

Predictions go to outputs/ocr/. Score them with: python -m training.evaluate_ocr
"""

import argparse
import csv
import math
import random
import time
from collections.abc import Callable

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel

from ocr.plate_format import normalize
from ocr.plate_reader import ALPHABET, END, MAX_LENGTH, PAD, PlateReader, decode, encode, normalise, prepare
from pipeline.config import PROJECT_ROOT, PlateReaderConfig
from training.evaluate_ocr import OCR_DIR, PREDICTIONS, score

WEIGHTS = PROJECT_ROOT / "models" / "trocr_plates"


def load_rows(*splits: str) -> list[dict]:
    with (OCR_DIR / "labels.csv").open(encoding="utf-8") as file:
        return [row for row in csv.DictReader(file) if row["split"] in splits]


def load_image(row: dict) -> np.ndarray:
    return cv2.imread(str(OCR_DIR / "images" / row["file"]))


def augment(image: np.ndarray) -> np.ndarray:
    """Vary framing, angle, sharpness and light, as detected plates from a gate camera would."""
    height, width = image.shape[:2]
    corners = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    shift = np.float32([[random.uniform(-0.05, 0.05) * width, random.uniform(-0.08, 0.08) * height] for _ in range(4)])
    matrix = cv2.getPerspectiveTransform(corners, corners + shift)
    image = cv2.warpPerspective(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)
    if random.random() < 0.4 and width > 80:
        scale = random.uniform(max(0.3, 60 / width), 1)
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if random.random() < 0.3:
        image = cv2.GaussianBlur(image, (3, 3), random.uniform(0.3, 1.2))
    if random.random() < 0.2:
        image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)  # infrared night mode
    noise = np.random.normal(0, random.uniform(0, 8), image.shape)
    return np.clip(image * random.uniform(0.4, 1.3) + random.uniform(-20, 20) + noise, 0, 255).astype(np.uint8)


class Plates(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        return torch.from_numpy(prepare(augment(load_image(row)))), encode(row["text"])


def collate(batch):
    images, texts = zip(*batch)
    longest = max(map(len, texts))
    return torch.stack(images), torch.tensor([t + [PAD] * (longest - len(t)) for t in texts])


def seed_worker(_) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def plate_model(name: str) -> VisionEncoderDecoderModel:
    """TrOCR with its 64,000-word vocabulary cut down to the characters on a plate."""
    model = VisionEncoderDecoderModel.from_pretrained(name)
    tokenizer = AutoTokenizer.from_pretrained(name)
    keep = [tokenizer.pad_token_id, tokenizer.eos_token_id, *tokenizer.convert_tokens_to_ids(list(ALPHABET))]
    if tokenizer.unk_token_id in keep:
        raise ValueError("the tokenizer has no token for some characters")

    words, output = model.decoder.model.decoder.embed_tokens, model.decoder.output_projection
    for layer in (words, output):
        layer.weight = torch.nn.Parameter(layer.weight[keep].detach().clone())
    words.num_embeddings = output.out_features = len(keep)
    words.padding_idx = PAD
    for config in (model.config.decoder, model.generation_config):
        config.pad_token_id, config.eos_token_id, config.bos_token_id = PAD, END, END
        config.decoder_start_token_id = END
    model.config.decoder.vocab_size = len(keep)
    return model


@torch.inference_mode()
def validate(model: VisionEncoderDecoderModel, rows: list[dict]) -> tuple[float, float]:
    model.eval()
    pairs = []
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        images = torch.from_numpy(np.stack([prepare(load_image(r)) for r in batch])).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.generate(normalise(images), max_new_tokens=MAX_LENGTH, num_beams=1, do_sample=False)
        for row, plate in zip(batch, tokens[:, 1:].tolist()):
            pairs.append((decode(plate), row["text"]))
    return score(pairs)


def train(settings: dict, workers: int) -> None:
    torch.manual_seed(0)
    rows = load_rows("train")
    real = [r for r in rows if r["source"] != "synthetic"]
    # Real plates count double, because there are fewer of them and they are what matters.
    loader = DataLoader(
        Plates(rows + real),
        batch_size=settings["batch"],
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        worker_init_fn=seed_worker,
        collate_fn=collate,
    )
    val_rows = load_rows("val")
    model = plate_model(settings["base_weights"]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=0.01)
    total, warmup = settings["epochs"] * len(loader), 300
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * s / total))
    )

    best = (-1.0, 0.0)
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        started, loss_sum = time.perf_counter(), 0.0
        for images, targets in loader:
            images, targets = images.cuda(), targets.cuda()
            inputs = torch.cat([torch.full_like(targets[:, :1], END), targets[:, :-1]], dim=1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(pixel_values=normalise(images), decoder_input_ids=inputs).logits
            loss = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), targets, ignore_index=PAD)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            loss_sum += loss.item()
        cer, accuracy = validate(model, val_rows)
        seconds = time.perf_counter() - started
        print(
            f"epoch {epoch}/{settings['epochs']}  loss {loss_sum / len(loader):.3f}  "
            f"validation: {accuracy:.1%} of plates right, CER {cer:.1%}  ({seconds:.0f} s)",
            flush=True,
        )
        if (accuracy, -cer) > best:
            best = (accuracy, -cer)
            model.save_pretrained(WEIGHTS)


def write_predictions(name: str, read: Callable[[np.ndarray], str]) -> None:
    rows = load_rows("val", "test")
    read(load_image(rows[0]))
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    with (PREDICTIONS / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["file", "text", "ms"])
        for row in rows:
            image = load_image(row)
            start = time.perf_counter()
            text = read(image)
            writer.writerow([row["file"], text, f"{1000 * (time.perf_counter() - start):.1f}"])


def evaluate() -> None:
    reader = PlateReader(PlateReaderConfig(weights=str(WEIGHTS)), "cuda:0" if torch.cuda.is_available() else "cpu")
    write_predictions("trocr_finetuned", lambda image: reader.read([image])[0].text)


def evaluate_pretrained(name: str) -> None:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = VisionEncoderDecoderModel.from_pretrained(name).to(device).eval()
    processor, tokenizer = AutoImageProcessor.from_pretrained(name), AutoTokenizer.from_pretrained(name)

    @torch.inference_mode()
    def read(image: np.ndarray) -> str:
        pixels = processor(image[:, :, ::-1].copy(), return_tensors="pt").pixel_values.to(device)
        tokens = model.generate(pixels, max_new_tokens=20)
        return normalize(tokenizer.batch_decode(tokens, skip_special_tokens=True)[0])

    write_predictions("trocr_pretrained", read)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR on Indian plates.")
    parser.add_argument("--evaluate", action="store_true", help="skip training")
    parser.add_argument("--pretrained", action="store_true", help="only test the original TrOCR")
    parser.add_argument("--workers", type=int, default=2, help="data-loading processes; lower it if RAM is short")
    args = parser.parse_args()

    settings = yaml.safe_load((PROJECT_ROOT / "config" / "training.yaml").read_text(encoding="utf-8"))["plate_reader"]
    if args.pretrained:
        evaluate_pretrained(settings["base_weights"])
        return
    if not args.evaluate:
        train(settings, args.workers)
    evaluate()


if __name__ == "__main__":  # required: Windows data-loading workers re-import this file
    main()
