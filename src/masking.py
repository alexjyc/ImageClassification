"""Shared RGB preprocessing for the mock and both pretrained encoders."""

import json
from hashlib import sha256
from random import Random

import numpy as np
from PIL import Image
import torch


IMAGE_SIZE = 224
PATCH_SIZE = 16
PATCH_GRID = IMAGE_SIZE // PATCH_SIZE
GRAY_FILL = 0.5
RESAMPLING = Image.Resampling.BICUBIC
MASK_PREPROCESSING = (IMAGE_SIZE, PATCH_SIZE, GRAY_FILL, RESAMPLING.name, "sha256-python-shuffle-v1")

type ImageID = tuple[str, str]


def effective_mask_seed(coverage: float, mask_seed: int | None) -> int | None:
    if isinstance(coverage, bool) or coverage not in (0.25, 0.5, 1.0):
        raise ValueError(f"Unsupported coverage: {coverage!r}")
    if coverage == 1.0:
        return None
    if type(mask_seed) is not int:
        raise ValueError("Partial coverage requires an integer mask seed")
    return mask_seed


def visible_patches(image_id: ImageID, coverage: float, mask_seed: int | None) -> torch.Tensor:
    """Select a prefix of the same patch permutation at each coverage."""
    seed = effective_mask_seed(coverage, mask_seed)
    if seed is None:
        return torch.ones((PATCH_GRID, PATCH_GRID), dtype=torch.bool, device="cpu")

    payload = json.dumps((image_id, seed), separators=(",", ":")).encode("utf-8")
    generator = Random(int.from_bytes(sha256(payload).digest(), "big"))
    patch_count = PATCH_GRID ** 2
    permutation = list(range(patch_count))
    generator.shuffle(permutation)
    visible = torch.zeros(patch_count, dtype=torch.bool, device="cpu")
    visible_count = int(coverage * patch_count)
    visible[permutation[:visible_count]] = True
    return visible.reshape(PATCH_GRID, PATCH_GRID)


def prepare_image(
    image: Image.Image, image_id: ImageID, coverage: float, mask_seed: int | None
) -> torch.Tensor:
    """Return resized, masked RGB pixels in [0, 1] in channel-first order."""
    visible = visible_patches(image_id, coverage, mask_seed)
    resized = image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), RESAMPLING)
    pixels = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float().div_(255)
    if coverage == 1.0:
        return pixels
    pixel_mask = visible.repeat_interleave(PATCH_SIZE, 0).repeat_interleave(PATCH_SIZE, 1)
    return pixels.masked_fill_(~pixel_mask, GRAY_FILL)
