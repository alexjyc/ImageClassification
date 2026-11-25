"""Measure the configured frozen backbone batch on one NVIDIA T4."""

import argparse

import torch

from src.backbones import load_clip, load_supervised_vit, require_device
from src.config import load_config
from src.masking import IMAGE_SIZE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/course.yaml")
    args = parser.parse_args()
    config = load_config(args.config)
    if config.device != "cuda" or config.checkpoints is None:
        parser.error("Use a course config with device: cuda and both checkpoint IDs.")

    try:
        device = require_device(config.device)
    except RuntimeError as error:
        parser.exit(1, f"{error}\n")
    gpu = torch.cuda.get_device_properties(device)
    if "T4" not in gpu.name or (gpu.major, gpu.minor) != (7, 5):
        parser.exit(1, f"Expected NVIDIA T4 (compute capability 7.5), found {gpu.name}.\n")

    gib = 1024 ** 3
    batch_size = config.feature_batch_size
    print(f"{gpu.name} · {gpu.total_memory / gib:.2f} GiB · PyTorch {torch.__version__} "
          f"· CUDA {torch.version.cuda} · feature batch {batch_size}", flush=True)
    images = torch.full((batch_size, 3, IMAGE_SIZE, IMAGE_SIZE), 0.5)
    for load, width in ((load_supervised_vit, 768), (load_clip, 512)):
        torch.cuda.reset_peak_memory_stats(device)
        backbone = load(config.checkpoints, config.device)
        embeddings = backbone.encode(images)
        if embeddings.shape != (batch_size, width) or not torch.isfinite(embeddings).all():
            raise RuntimeError(f"Unexpected embeddings from {backbone.checkpoint}")
        peak = torch.cuda.max_memory_allocated(device) / gib
        reserved = torch.cuda.max_memory_reserved(device) / gib
        print(f"{backbone.checkpoint} · peak allocated {peak:.2f} GiB "
              f"· peak reserved {reserved:.2f} GiB", flush=True)
        del backbone
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
