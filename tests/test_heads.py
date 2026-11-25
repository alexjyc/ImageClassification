import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.data.course import CourseHierarchy, ImageRecord
from src.data.splits import SplitManifest, SplitRow


@pytest.fixture
def course_split():
    hierarchy = CourseHierarchy(
        {0: "bird", 1: "dog", 2: "reptile", 3: "novel"},
        {
            4: "hawk, raptor", 9: "poodle", 16: "lizard", 33: "owl",
            44: "robin", 56: "turtle", 87: "novel",
        },
        {4: 0, 9: 1, 16: 2, 33: 0, 44: 0, 56: 2},
    )
    rows = tuple(
        SplitRow(ImageRecord("train", f"fit-{child}.jpg", parent, child), "fit")
        for child, parent in ((4, 0), (16, 2), (33, 0), (56, 2))
    ) + (
        SplitRow(ImageRecord("train", "fit-other.jpg", 0, 4), "fit"),
        SplitRow(ImageRecord("train", "eval-known.jpg", 0, 4), "eval", "A"),
        SplitRow(ImageRecord("train", "eval-robin.jpg", 0, 44), "eval", "B"),
        SplitRow(ImageRecord("train", "eval-poodle.jpg", 1, 9), "eval", "C"),
    )
    split = SplitManifest("research-parent", 1, 7, (2, 0), (33, 56, 16, 4), rows)
    return hierarchy, split


def test_layout_remaps_to_numeric_order_across_interleaved_branches(course_split):
    from src.heads import ClassLayout

    layout = ClassLayout.from_split(*course_split)
    assert layout.superclasses.to_official == (0, 2)
    assert layout.superclasses.to_dense == {0: 0, 2: 1}
    assert layout.subclasses.to_official == (4, 16, 33, 56)
    assert layout.subclasses.to_dense == {4: 0, 16: 1, 33: 2, 56: 3}
    assert layout.children_by_parent == ((0, 2), (1, 3))
    assert layout.parent_by_child == (0, 1, 0, 1)


def test_flat_distributions_route_by_parent_mass_and_break_ties_by_id(course_split):
    from src.heads import ClassLayout, FlatHead, flat_distribution

    layout = ClassLayout.from_split(*course_split)
    logits = torch.tensor([[3.0, 4.0, 3.0, 1.0], [1.0, 1.0, 1.0, 1.0]]).log()
    head = FlatHead(4, layout)
    with torch.no_grad():
        head.leaf_head.weight.copy_(torch.eye(4))
        head.leaf_head.bias.zero_()

    for output in (flat_distribution(logits, layout), head(logits)):
        assert output.layout == layout
        assert output.parent_logits is None
        torch.testing.assert_close(output.leaf_logits, logits)
        torch.testing.assert_close(
            output.leaf_probs, torch.tensor([[3 / 11, 4 / 11, 3 / 11, 1 / 11], [0.25] * 4])
        )
        torch.testing.assert_close(
            output.parent_probs, torch.tensor([[6 / 11, 5 / 11], [0.5, 0.5]])
        )
        torch.testing.assert_close(
            output.conditional_leaf_probs, torch.tensor([[0.5, 0.8, 0.5, 0.2], [0.5] * 4])
        )
        assert layout.subclasses.to_official[output.leaf_probs[0].argmax()] == 16
        assert layout.superclasses.to_official[output.parent_probs[0].argmax()] == 0
        assert layout.superclasses.to_official[output.parent_probs[1].argmax()] == 0
        assert layout.subclasses.to_official[output.leaf_probs[1].argmax()] == 4

    loss = head.loss(logits, torch.tensor([1, 0]), torch.tensor([1, 2]))
    torch.testing.assert_close(loss, -torch.tensor([4 / 11, 0.25]).log().mean())


def test_flat_conditional_softmax_survives_underflow_in_parent_mass(course_split):
    from src.heads import ClassLayout, flat_distribution

    layout = ClassLayout.from_split(*course_split)
    logits = torch.tensor([[400.0, 0.0, 400.0, 1.0]])
    output = flat_distribution(logits, layout)
    assert output.parent_probs[0, 1] == 0
    torch.testing.assert_close(
        output.conditional_leaf_probs, torch.tensor([[0.5, 0.2689414, 0.5, 0.7310586]])
    )


def test_hierarchical_distribution_uses_branch_probabilities_in_global_leaf_order(course_split):
    from src.heads import ClassLayout, HierarchicalHead

    layout = ClassLayout.from_split(*course_split)
    head = HierarchicalHead(3, layout)
    with torch.no_grad():
        for layer in (head.parent_head, *head.child_heads):
            layer.weight.zero_()
        head.parent_head.bias.copy_(torch.tensor([2.0, 1.0]).log())
        head.child_heads[0].bias.copy_(torch.tensor([1.0, 3.0]).log())
        head.child_heads[1].bias.copy_(torch.tensor([9.0, 1.0]).log())

    output = head(torch.zeros(1, 3))
    torch.testing.assert_close(output.parent_logits, torch.tensor([[2.0, 1.0]]).log())
    torch.testing.assert_close(output.leaf_logits, torch.tensor([[1.0, 9.0, 3.0, 1.0]]).log())
    torch.testing.assert_close(output.parent_probs, torch.tensor([[2 / 3, 1 / 3]]))
    torch.testing.assert_close(
        output.conditional_leaf_probs, torch.tensor([[0.25, 0.9, 0.75, 0.1]])
    )
    torch.testing.assert_close(
        output.leaf_probs, torch.tensor([[1 / 6, 0.3, 0.5, 1 / 30]])
    )


def test_hierarchical_loss_weights_each_example_and_updates_its_true_child_block(course_split):
    from src.heads import ClassLayout, HierarchicalHead

    layout = ClassLayout.from_split(*course_split)
    head = HierarchicalHead(3, layout)
    with torch.no_grad():
        for layer in (head.parent_head, *head.child_heads):
            layer.weight.zero_()
            layer.bias.zero_()
        head.parent_head.bias.copy_(torch.tensor([3.0, 1.0]).log())
        head.child_heads[1].bias.copy_(torch.tensor([1.0, 3.0]).log())

    loss = head.loss(torch.eye(3), torch.tensor([0, 0, 1]), torch.tensor([2, 0, 1]))
    expected = -torch.tensor([0.75 * 0.5, 0.75 * 0.5, 0.25 * 0.25]).log().mean()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(
        head.parent_head.weight.grad,
        torch.tensor([[-0.25, -0.25, 0.75], [0.25, 0.25, -0.75]]) / 3,
    )
    torch.testing.assert_close(
        head.child_heads[0].weight.grad, torch.tensor([[0.5, -0.5, 0.0], [-0.5, 0.5, 0.0]]) / 3
    )
    torch.testing.assert_close(
        head.child_heads[1].weight.grad, torch.tensor([[0.0, 0.0, -0.75], [0.0, 0.0, 0.75]]) / 3
    )


def test_fit_uses_cached_id_order_and_seed_without_updating_the_encoder(course_split):
    from src.features import FeatureBatch
    from src.heads import fit_heads

    cached_order = (56, 4, 33, 16)
    encoder = nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        encoder.weight.copy_(torch.eye(4))
    batch = FeatureBatch(
        tuple(("train", f"fit-{child}.jpg") for child in cached_order), encoder(torch.eye(4))
    )
    options = {"epochs": 20, "batch_size": 3, "learning_rate": 0.1, "head_seed": 42}
    with torch.random.fork_rng():
        torch.manual_seed(12)
        first = fit_heads(batch, *course_split, **options)
        torch.manual_seed(97)
        second = fit_heads(batch, *course_split, **options)
    for trained, repeated in zip(first, second, strict=True):
        output = trained(batch.embeddings.detach())
        predictions = tuple(
            output.layout.subclasses.to_official[index] for index in output.leaf_probs.argmax(1)
        )
        assert predictions == cached_order
        torch.testing.assert_close(trained.state_dict(), repeated.state_dict(), rtol=0, atol=0)
    assert encoder.weight.grad is None
    torch.testing.assert_close(encoder.weight, torch.eye(4))


def test_fit_rejects_known_eval_rows(course_split):
    from src.features import FeatureBatch
    from src.heads import fit_heads

    batch = FeatureBatch((("train", "eval-known.jpg"),), torch.ones(1, 4))
    with pytest.raises(ValueError):
        fit_heads(batch, *course_split, head_seed=7, epochs=1)


class TinyTextEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(5.0).log())
        self.text = nn.Embedding.from_pretrained(
            torch.tensor([[3.0, 0.0], [0.0, 7.0], [-1.0, 0.0], [0.0, -2.0]])
        )
        self.encode_calls = 0

    def encode_text(self, tokens, normalize=False):
        assert not self.training
        assert not torch.is_grad_enabled()
        self.encode_calls += 1
        vectors = self.text(tokens[:, 0])
        return F.normalize(vectors, dim=1) if normalize else vectors


def test_clip_uses_only_known_first_aliases_and_reuses_normalized_text(course_split, monkeypatch):
    import open_clip

    from src.backbones import FrozenBackbone
    from src.heads import CLIPZeroShot

    prompt_batches = []

    def get_tokenizer(model_name):
        assert model_name == "ViT-B-16"

        def tokenize(prompts):
            prompt_batches.append(tuple(prompts))
            return torch.arange(len(prompts)).unsqueeze(1)

        return tokenize

    monkeypatch.setattr(open_clip, "get_tokenizer", get_tokenizer)
    model = TinyTextEncoder()
    backbone = FrozenBackbone(model, checkpoint="open_clip:ViT-B-16:openai")
    classifier = CLIPZeroShot.from_split(
        backbone, *course_split, model_name="ViT-B-16", prompt_template="a photo of a {label}"
    )
    output = classifier(torch.tensor([[6.0, 8.0]]))
    other = classifier(torch.tensor([[0.0, 2.0]]))

    assert prompt_batches == [
        ("a photo of a hawk", "a photo of a lizard", "a photo of a owl", "a photo of a turtle")
    ]
    assert model.encode_calls == 1
    assert classifier.text_embeddings.device.type == "cpu"
    assert not torch.is_inference(classifier.text_embeddings)
    assert not classifier.text_embeddings.requires_grad
    torch.testing.assert_close(output.leaf_logits, torch.tensor([[3.0, 4.0, -3.0, -4.0]]))
    torch.testing.assert_close(other.leaf_logits, torch.tensor([[0.0, 5.0, 0.0, -5.0]]))
    torch.testing.assert_close(
        output.parent_probs[0], output.leaf_probs[0].reshape(2, 2).sum(dim=0)
    )
