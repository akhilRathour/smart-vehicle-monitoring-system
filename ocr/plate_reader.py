"""Reads the text on a plate crop with a TrOCR model fine-tuned on Indian plates."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
from transformers import VisionEncoderDecoderModel
from transformers.utils.logging import disable_progress_bar

from pipeline.config import PlateReaderConfig, resolve_path

# The model writes one character per step and knows nothing else.
ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
PAD, END, FIRST_CHARACTER = 0, 1, 2  # END also starts a sequence, as in the original TrOCR
MAX_LENGTH = 12
IMAGE_SIZE = 384


@dataclass
class Reading:
    text: str
    confidence: float  # the model's probability that the whole plate is right


def encode(text: str) -> list[int]:
    return [ALPHABET.index(c) + FIRST_CHARACTER for c in text] + [END]


def decode(tokens: list[int]) -> str:
    return "".join(ALPHABET[t - FIRST_CHARACTER] for t in tokens if t >= FIRST_CHARACTER)


def prepare(image: np.ndarray) -> np.ndarray:
    """BGR crop to the square RGB input TrOCR expects. The stretching is the same in training."""
    image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))


def normalise(images: torch.Tensor) -> torch.Tensor:
    return images.float() / 127.5 - 1


class PlateReader:
    def __init__(self, config: PlateReaderConfig, device: str):
        weights = resolve_path(config.weights)
        if not weights.exists():
            raise FileNotFoundError(f"{weights} not found. Train it with: python -m training.train_trocr")
        self._device = device
        disable_progress_bar()
        # Half precision is slow or unsupported on CPUs.
        dtype = torch.float32 if device == "cpu" else torch.float16
        self._model = VisionEncoderDecoderModel.from_pretrained(weights, dtype=dtype).to(device).eval()
        self.read([np.zeros((30, 120, 3), dtype=np.uint8)])

    @torch.inference_mode()
    def read(self, crops: list[np.ndarray]) -> list[Reading]:
        if not crops:
            return []
        images = torch.from_numpy(np.stack([prepare(c) for c in crops])).to(self._device)
        output = self._model.generate(
            normalise(images).to(self._model.dtype),
            max_new_tokens=MAX_LENGTH,
            num_beams=1,
            do_sample=False,
            decoder_start_token_id=END,
            eos_token_id=END,
            pad_token_id=PAD,
            output_scores=True,
            return_dict_in_generate=True,
        )
        tokens = output.sequences[:, 1:]
        steps = torch.stack(output.scores, dim=1).float().softmax(-1)
        chosen = steps.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
        chosen = chosen.masked_fill(tokens == PAD, 1.0)  # steps after the end of a shorter plate
        return [Reading(decode(t), float(c)) for t, c in zip(tokens.tolist(), chosen.prod(1))]
