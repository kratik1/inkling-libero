"""Model ID, action codec, prompt and image preprocessing shared by LIBERO training and evaluation.

Everything here has to be byte-identical between the two, so it lives in one place.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

from inkling_libero.libero_env import RESOLUTION

# Tinker's free variant of Inkling 2 Mini: $0 for training, sampling and prefill,
# 64K context, rate limited. The paid IDs are the same string without ":free".
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
RENDERER_NAME = "tml_v0"


def require_free(model_id: str) -> str:
    """Stop before anything billable: only Tinker's ':free' model IDs may be used."""
    if not model_id.endswith(":free"):
        raise SystemExit(
            f"Refusing to use {model_id!r}: it is not a ':free' Tinker model ID and would be billed."
        )
    return model_id

# Reasoning effort is rendered as a system message. 0 trains and samples the
# model to answer with actions directly instead of thinking first.
EFFORT = 0.0

CHUNK = 8  # actions predicted per model call
ACTION_DIM = 7  # dx dy dz droll dpitch dyaw gripper
N_BINS = 1000  # integers 0..999 are single tokens in Inkling 2's tokenizer
TOP_BIN = N_BINS - 1
JPEG_QUALITY = 90
FORMATS = ("spaced", "packed")
CAMERAS = ("image", "wrist_image")  # third-person first, then wrist

# Per-dimension action min and max from the dataset's meta/stats.json. Training
# and evaluation both read this file, so the binning cannot drift between them.
STATS_PATH = Path(__file__).with_name("libero_action_stats.json")

_NUMBER = r"(?:0|[1-9]\d{0,2})"
_PATTERNS = {
    "spaced": re.compile(rf"{_NUMBER}(?: {_NUMBER})*"),
    "packed": re.compile(r"(?:\d{3})+"),
}
_FORMAT_TEXT = {
    "spaced": f"{CHUNK * ACTION_DIM} integers from 0 to {TOP_BIN} on one line, separated by single spaces",
    "packed": (
        f"{CHUNK * ACTION_DIM} integers from 0 to {TOP_BIN}, each written as exactly three digits "
        "(7 as 007), with nothing between them"
    ),
}


def stats_sha256(path: Path = STATS_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ActionCodec:
    """Actions <-> text, for one of FORMATS."""

    def __init__(self, action_format: str, stats_path: Path = STATS_PATH):
        if action_format not in FORMATS:
            raise ValueError(f"unknown action format {action_format!r}")
        if not stats_path.exists():
            raise SystemExit(
                f"{stats_path} is missing; create it with python -m inkling_libero.libero_data --write-stats"
            )
        stats = json.loads(stats_path.read_text())
        self.format = action_format
        self.low = np.asarray(stats["min"], dtype=np.float64)
        self.high = np.asarray(stats["max"], dtype=np.float64)
        self.system_prompt = (
            "You control a Franka Panda robot arm with a parallel gripper. The first image is "
            "a third-person view and the second is from the wrist camera. Predict the next "
            f"{CHUNK} actions; each is {ACTION_DIM} numbers: dx dy dz droll dpitch dyaw gripper. "
            f"Reply with {_FORMAT_TEXT[action_format]}, the {CHUNK} actions in order. "
            "Reply with the numbers only."
        )

    def to_bins(self, actions: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(actions, dtype=np.float64) - self.low) / (self.high - self.low)
        return np.clip(np.rint(scaled * TOP_BIN), 0, TOP_BIN).astype(int)

    def from_bins(self, bins: np.ndarray) -> np.ndarray:
        return self.low + np.asarray(bins, dtype=np.float64) / TOP_BIN * (self.high - self.low)

    def encode(self, actions: np.ndarray) -> str:
        """[CHUNK, ACTION_DIM] actions -> one line of text."""
        bins = self.to_bins(actions).reshape(-1)
        if self.format == "spaced":
            return " ".join(str(b) for b in bins)
        return "".join(f"{b:03d}" for b in bins)

    def decode(self, text: str) -> np.ndarray:
        """Inverse of encode, gripper snapped to -1 or +1. Returns [k, ACTION_DIM], k possibly 0.

        Text that is not exactly in the active format gives no actions. A short
        reply is cut to whole actions; anything past CHUNK actions is dropped.
        """
        text = text.strip()
        if not _PATTERNS[self.format].fullmatch(text):
            return np.zeros((0, ACTION_DIM), dtype=np.float32)
        if self.format == "spaced":
            bins = [int(token) for token in text.split(" ")]
        else:
            bins = [int(text[i : i + 3]) for i in range(0, len(text), 3)]
        k = min(len(bins) // ACTION_DIM, CHUNK)
        actions = self.from_bins(np.asarray(bins[: k * ACTION_DIM]).reshape(k, ACTION_DIM))
        actions[:, -1] = np.where(actions[:, -1] >= 0, 1.0, -1.0)
        return actions.astype(np.float32)


def chunk_at(actions: np.ndarray, t: int) -> np.ndarray:
    """The CHUNK actions from step t, padded past the episode's end with its last action."""
    return actions[np.minimum(np.arange(t, t + CHUNK), len(actions) - 1)]


# --------------------------------------------------------------------- images

# A square covering 90% of the image area (243 px of 256), as in OpenVLA's crop augmentation.
CROP_SIZE = round(RESOLUTION * math.sqrt(0.9))
JITTER = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.05}


def _shift_hue(image: Image.Image, shift: float) -> Image.Image:
    """torchvision's hue jitter for PIL images: rotate the HSV hue channel."""
    h, s, v = image.convert("HSV").split()
    rotated = (np.asarray(h).astype(int) + round(shift * 255)) % 256
    return Image.merge("HSV", (Image.fromarray(rotated.astype(np.uint8)), s, v)).convert("RGB")


def _color_jitter(image: Image.Image, rng: np.random.Generator) -> Image.Image:
    """torchvision ColorJitter semantics: factors drawn around 1, applied in a random order."""
    order = rng.permutation(4)
    factors = [rng.uniform(1 - JITTER[k], 1 + JITTER[k]) for k in ("brightness", "contrast", "saturation")]
    hue = rng.uniform(-JITTER["hue"], JITTER["hue"])
    ops = [
        lambda im: ImageEnhance.Brightness(im).enhance(factors[0]),
        lambda im: ImageEnhance.Contrast(im).enhance(factors[1]),
        lambda im: ImageEnhance.Color(im).enhance(factors[2]),
        lambda im: _shift_hue(im, hue),
    ]
    for i in order:
        image = ops[i](image)
    return image


def encode_jpeg(image: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def prepare_image(image: np.ndarray, rng: np.random.Generator | None = None) -> str:
    """Crop to 90% of the area, resize back to full size, encode as a JPEG data URI.

    Training passes a generator for a random crop position and colour jitter;
    evaluation passes none for a centre crop and no jitter. The cookbook passes
    a data URI through to the model untouched, whereas a path or PIL image would
    be re-encoded as JPEG at its default quality.
    """
    if image.shape != (RESOLUTION, RESOLUTION, 3) or image.dtype != np.uint8:
        raise ValueError(f"expected a {RESOLUTION}x{RESOLUTION} RGB uint8 image, got {image.shape} {image.dtype}")
    if rng is None:
        top = left = (RESOLUTION - CROP_SIZE) // 2
    else:
        top, left = (int(x) for x in rng.integers(0, RESOLUTION - CROP_SIZE + 1, size=2))
    pil = Image.fromarray(image).crop((left, top, left + CROP_SIZE, top + CROP_SIZE))
    pil = pil.resize((RESOLUTION, RESOLUTION), Image.Resampling.BILINEAR)
    if rng is not None:
        pil = _color_jitter(pil, rng)
    jpeg = encode_jpeg(np.asarray(pil))
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")


def build_messages(
    instruction: str, image_uris: list[str], system_prompt: str, actions_text: str | None = None
) -> list[dict]:
    """Conversation for one decision step; pass actions_text to make a training example."""
    content = [{"type": "image", "image": uri} for uri in image_uris]
    content.append({"type": "text", "text": f"Task: {instruction}"})
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content},
    ]
    if actions_text is not None:
        messages.append({"role": "assistant", "content": actions_text})
    return messages
