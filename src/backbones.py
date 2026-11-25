"""Frozen image encoders with checkpoint-specific normalization."""

import torch
from torch import nn
from torchvision import models
from torchvision.transforms.functional import normalize

from src.config import Checkpoints


def require_device(device: str) -> torch.device:
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but PyTorch cannot access an NVIDIA GPU. "
            "Check nvidia-smi and the locked Linux environment. See docs/gcloud-t4.md."
        )
    return resolved


class FrozenBackbone:
    def __init__(
        self,
        model: nn.Module,
        *,
        checkpoint: str,
        mean: tuple[float, float, float] = (0.0, 0.0, 0.0),
        std: tuple[float, float, float] = (1.0, 1.0, 1.0),
        device: str = "cpu",
    ):
        self.device = require_device(device)
        self.model = model.to(self.device).requires_grad_(False).eval()
        self.checkpoint = checkpoint
        self.mean = mean
        self.std = std

    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Embed a batch of unnormalized RGB images and return ordinary CPU tensors."""
        self.model.eval()
        with torch.inference_mode():
            inputs = normalize(images.to(self.device), self.mean, self.std)
            features = self._encode(inputs).to(device="cpu", dtype=torch.float32)
        # A trainable head must be able to save its input for backward.
        with torch.inference_mode(False):
            return features.detach().clone()

    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.model(images)


class _OpenCLIPBackbone(FrozenBackbone):
    def _encode(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(images, normalize=True)


def load_supervised_vit(checkpoints: Checkpoints, device: str) -> FrozenBackbone:
    require_device(device)
    weights = models.ViT_B_16_Weights[checkpoints.supervised_vit]
    model = models.vit_b_16(weights=weights)
    # Torchvision's ViT passes the encoder CLS token to this classification head.
    model.heads = nn.Identity()
    preset = weights.transforms()
    return FrozenBackbone(
        model,
        checkpoint=f"torchvision:vit_b_16:{weights.name}",
        mean=tuple(preset.mean),
        std=tuple(preset.std),
        device=device,
    )


def load_clip(checkpoints: Checkpoints, device: str) -> FrozenBackbone:
    require_device(device)
    import open_clip

    name, tag = checkpoints.clip_model, checkpoints.clip_pretrained
    quick_gelu = bool(open_clip.get_pretrained_cfg(name, tag).get("quick_gelu", False))
    model = open_clip.create_model(
        name, pretrained=tag, require_pretrained=True, force_quick_gelu=quick_gelu
    )
    preset = open_clip.get_model_preprocess_cfg(model)
    checkpoint = f"open_clip:{name}:{tag}"
    if quick_gelu:
        checkpoint += ":quick-gelu"
    return _OpenCLIPBackbone(
        model,
        checkpoint=checkpoint,
        mean=tuple(preset["mean"]),
        std=tuple(preset["std"]),
        device=device,
    )
