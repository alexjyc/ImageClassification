"""Extract and cache ordered image embeddings for a run partition."""

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from PIL import Image
import torch

from src.backbones import FrozenBackbone
from src.config import DEFAULT_FEATURE_BATCH_SIZE
from src.data.course import ImageRecord
from src.masking import ImageID, MASK_PREPROCESSING, effective_mask_seed, prepare_image


@dataclass(frozen=True)
class FeatureBatch:
    image_ids: tuple[ImageID, ...]
    embeddings: torch.Tensor


def extract_features(
    records: Sequence[ImageRecord],
    read_image: Callable[[ImageRecord], Image.Image],
    backbone: FrozenBackbone,
    *,
    cache_dir: str | Path,
    dataset: str,
    split_identity: str,
    role: Literal["fit", "known_val", "eval", "test"],
    coverage: float,
    mask_seed: int | None = None,
    batch_size: int = DEFAULT_FEATURE_BATCH_SIZE,
) -> FeatureBatch:
    """Load or extract features keyed to the dataset revision and ordered partition."""
    if role == "fit" and coverage != 1.0:
        raise ValueError("Head fitting uses full coverage")
    if not records or batch_size < 1:
        raise ValueError("Feature extraction requires images and a positive batch size")
    seed = effective_mask_seed(coverage, mask_seed)
    image_ids = tuple(record.image_id for record in records)
    identity = {
        "dataset": dataset,
        "split_identity": split_identity,
        "role": role,
        "image_ids": image_ids,
        "checkpoint": backbone.checkpoint,
        "device": str(backbone.device),
        "preprocessing": (MASK_PREPROCESSING, backbone.mean, backbone.std),
        "coverage": float(coverage),
        "mask_seed": seed,
    }
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    cache_path = Path(cache_dir) / f"{sha256(canonical).hexdigest()}.pt"
    with torch.inference_mode(False):
        try:
            saved = torch.load(cache_path, weights_only=True, map_location="cpu")
        except FileNotFoundError:
            saved = None
        if saved is not None:
            embeddings = saved["embeddings"]
            if (
                saved["image_ids"] != image_ids
                or embeddings.ndim != 2
                or len(embeddings) != len(image_ids)
            ):
                raise ValueError(f"Feature cache does not match its image IDs: {cache_path}")
            return FeatureBatch(image_ids, embeddings)

    batches = []
    for start in range(0, len(records), batch_size):
        images = torch.stack([
            prepare_image(read_image(record), record.image_id, coverage, seed)
            for record in records[start : start + batch_size]
        ])
        batches.append(backbone.encode(images))
    with torch.inference_mode(False):
        embeddings = torch.cat(batches)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cache_path.parent, delete_on_close=False) as handle:
        torch.save({"image_ids": image_ids, "embeddings": embeddings}, handle)
        handle.close()
        Path(handle.name).replace(cache_path)
    return FeatureBatch(image_ids, embeddings)
