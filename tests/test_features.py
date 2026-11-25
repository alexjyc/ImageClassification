from pathlib import Path

from PIL import Image
import pytest
import torch
from torch import nn

from src.config import load_config
from src.data.course import ImageRecord


class ImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.BatchNorm1d(3)
        self.inputs = []

    def forward(self, images):
        assert torch.is_inference_mode_enabled()
        assert not self.training
        self.inputs.append(images.clone())
        return self.norm(images.mean(dim=(2, 3)))


@pytest.fixture
def data():
    records = (
        ImageRecord("train", "1.jpg"),
        ImageRecord("train", "2.jpg"),
        ImageRecord("test", "1.jpg"),
    )
    images = {
        record.image_id: Image.new("RGB", (40, 32), color)
        for record, color in zip(records, [(20, 80, 120), (40, 90, 140), (60, 100, 220)])
    }
    return records, lambda record: images[record.image_id]


def extract(tmp_path, data, backbone, **overrides):
    from src.features import extract_features

    records, read_image = data
    options = {
        "cache_dir": tmp_path, "dataset": "mock-v1", "split_identity": "split-1",
        "role": "eval", "coverage": 1.0, "mask_seed": 11, "batch_size": 2,
    }
    return extract_features(records, read_image, backbone, **{**options, **overrides})


def test_frozen_features_remain_usable_for_head_training(tmp_path, data):
    from src.backbones import FrozenBackbone

    model = ImageEncoder()
    backbone = FrozenBackbone(model, checkpoint="mock-a")
    initial = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    with torch.inference_mode():
        batch = extract(tmp_path, data, backbone, role="fit")
    assert batch.image_ids == tuple(record.image_id for record in data[0])
    assert batch.embeddings.shape == (3, 3)
    assert batch.embeddings.device.type == "cpu"
    assert not torch.is_inference(batch.embeddings)
    head = torch.ones((3, 2), requires_grad=True)
    (batch.embeddings @ head).sum().backward()
    assert head.grad is not None
    assert len(model.inputs) == 2
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in model.parameters())
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, initial[name])


@pytest.mark.parametrize("role", ["known_val", "eval", "test"])
def test_full_view_hits_cache_across_mask_seeds_without_decoding(tmp_path, data, role):
    from src.backbones import FrozenBackbone

    backbone = FrozenBackbone(ImageEncoder(), checkpoint="mock-a")
    first = extract(tmp_path, data, backbone, role=role)

    def unexpected_read(record):
        pytest.fail(f"Cache hit decoded {record.image_id}")

    with torch.inference_mode():
        cached = extract(tmp_path, (data[0], unexpected_read), backbone, role=role, mask_seed=33)
    assert not torch.is_inference(cached.embeddings)
    assert torch.equal(cached.embeddings, first.embeddings)
    assert cached.image_ids == first.image_ids
    assert len(list(tmp_path.glob("*.pt"))) == 1


def test_cache_misses_when_inputs_change_and_preserves_order(tmp_path, data):
    from src.backbones import FrozenBackbone

    backbone = FrozenBackbone(ImageEncoder(), checkpoint="mock-a")
    baseline = extract(tmp_path, data, backbone, coverage=0.25)

    for changes in (
        {"dataset": "mock-v2"},
        {"split_identity": "split-2"},
        {"role": "known_val"},
        {"coverage": 0.5},
        {"mask_seed": 22},
    ):
        before = len(backbone.model.inputs)
        extract(tmp_path, data, backbone, **{"coverage": 0.25, **changes})
        assert len(backbone.model.inputs) > before
    for other in (
        FrozenBackbone(ImageEncoder(), checkpoint="mock-b"),
        FrozenBackbone(ImageEncoder(), checkpoint="mock-a", mean=(0.5, 0.5, 0.5)),
    ):
        extract(tmp_path, data, other, coverage=0.25)
        assert other.model.inputs

    records, read_image = data
    reordered = extract(tmp_path, (records[::-1], read_image), backbone, coverage=0.25)
    subset = extract(tmp_path, (records[1:], read_image), backbone, coverage=0.25)
    assert reordered.image_ids == baseline.image_ids[::-1]
    assert torch.equal(reordered.embeddings, baseline.embeddings.flip(0))
    assert subset.image_ids == baseline.image_ids[1:]
    assert torch.equal(subset.embeddings, baseline.embeddings[1:])
    assert len(list(tmp_path.glob("*.pt"))) == 10


def test_compared_backbones_normalize_the_same_masked_pixels(tmp_path, data):
    from src.backbones import FrozenBackbone

    first = FrozenBackbone(ImageEncoder(), checkpoint="mock-a")
    second = FrozenBackbone(ImageEncoder(), checkpoint="mock-b", mean=(0.25, 0.25, 0.25))
    extract(tmp_path, data, first, coverage=0.5)
    extract(tmp_path, data, second, coverage=0.5)

    for left, right in zip(first.model.inputs, second.model.inputs, strict=True):
        torch.testing.assert_close(left, right + 0.25)
        assert (left == 0.5).any()


def test_masked_fit_is_rejected(tmp_path, data):
    from src.backbones import FrozenBackbone

    backbone = FrozenBackbone(ImageEncoder(), checkpoint="mock-a")
    with pytest.raises(ValueError, match="full coverage"):
        extract(tmp_path, data, backbone, role="fit", coverage=0.5)
    assert not backbone.model.inputs
    assert not list(tmp_path.iterdir())


def test_cuda_unavailable_fails_before_loading_weights(monkeypatch):
    from torchvision import models

    from src.backbones import load_supervised_vit

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def unexpected_download(**kwargs):
        pytest.fail("Weights were requested before CUDA was checked")

    monkeypatch.setattr(models, "vit_b_16", unexpected_download)
    config = load_config(Path(__file__).resolve().parents[1] / "configs/course.yaml")
    with pytest.raises(RuntimeError, match="nvidia-smi"):
        load_supervised_vit(config.checkpoints, config.device)


def test_supervised_wrapper_returns_the_cls_embedding(monkeypatch):
    from torchvision import models
    from torchvision.models.vision_transformer import VisionTransformer
    from torchvision.transforms.functional import normalize

    from src.backbones import load_supervised_vit

    config = load_config(Path(__file__).resolve().parents[1] / "configs/course.yaml")
    with torch.random.fork_rng():
        torch.manual_seed(44)
        model = VisionTransformer(224, 16, 1, 2, 8, 16, num_classes=3)
    weights = models.ViT_B_16_Weights.IMAGENET1K_V1
    preset = weights.transforms()

    def create(*, weights):
        assert weights is models.ViT_B_16_Weights.IMAGENET1K_V1
        return model

    monkeypatch.setattr(models, "vit_b_16", create)
    backbone = load_supervised_vit(config.checkpoints, "cpu")
    images = torch.full((2, 3, 224, 224), 0.75)
    encoded = backbone.encode(images)
    with torch.no_grad():
        patches = model._process_input(normalize(images, preset.mean, preset.std))
        tokens = torch.cat((model.class_token.expand(2, -1, -1), patches), dim=1)
        expected = model.encoder(tokens)[:, 0]
    assert encoded.shape == (2, 8)
    torch.testing.assert_close(encoded, expected)


def test_clip_wrapper_matches_openai_activation_and_returns_normalized_features(monkeypatch):
    import open_clip
    from torchvision.transforms.functional import normalize

    from src.backbones import load_clip

    config = load_config(Path(__file__).resolve().parents[1] / "configs/course.yaml")
    mean, std = (0.2, 0.3, 0.4), (0.5, 0.6, 0.7)
    with torch.random.fork_rng():
        torch.manual_seed(44)
        model = open_clip.CLIP(
            embed_dim=8,
            vision_cfg={"image_size": 224, "patch_size": 16, "width": 64, "layers": 1},
            text_cfg={"context_length": 8, "vocab_size": 32, "width": 64, "heads": 1, "layers": 1},
            quick_gelu=True,
        )
    model.visual.preprocess_cfg = {"size": (224, 224), "mean": mean, "std": std}

    def create(model_name, *, pretrained, require_pretrained, force_quick_gelu=False):
        assert (model_name, pretrained, require_pretrained) == ("ViT-B-16", "openai", True)
        assert force_quick_gelu
        return model

    monkeypatch.setattr(open_clip, "create_model", create)
    backbone = load_clip(config.checkpoints, "cpu")
    assert backbone.checkpoint == "open_clip:ViT-B-16:openai:quick-gelu"
    images = torch.full((2, 3, 224, 224), 0.75)
    encoded = backbone.encode(images)
    with torch.no_grad():
        expected = model.encode_image(normalize(images, mean, std), normalize=True)
    assert encoded.shape == (2, 8)
    torch.testing.assert_close(encoded, expected)
    torch.testing.assert_close(torch.linalg.vector_norm(encoded, dim=1), torch.ones(2))
