"""Classifiers over cached image embeddings for one retained label hierarchy."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from src.backbones import FrozenBackbone
from src.data.course import CourseHierarchy, LabelIndex
from src.data.splits import SplitManifest
from src.features import FeatureBatch


@dataclass(frozen=True)
class ClassLayout:
    superclasses: LabelIndex
    subclasses: LabelIndex
    parent_by_child: tuple[int, ...]
    children_by_parent: tuple[tuple[int, ...], ...]

    @classmethod
    def from_split(cls, hierarchy: CourseHierarchy, split: SplitManifest) -> "ClassLayout":
        parents, children = hierarchy.dense_indices(
            split.known_superclass_ids, split.known_subclass_ids
        )
        parent_by_child = tuple(
            parents.to_dense[hierarchy.parent_by_subclass[leaf]] for leaf in children.to_official
        )
        children_by_parent = tuple(
            tuple(child for child, owner in enumerate(parent_by_child) if owner == parent)
            for parent in range(len(parents.to_official))
        )
        if not children_by_parent or any(not branch for branch in children_by_parent):
            raise ValueError("Each retained superclass needs at least one retained subclass")
        return cls(parents, children, parent_by_child, children_by_parent)


@dataclass(frozen=True)
class ClassifierOutput:
    """Columns follow the numeric ID order in layout, which also resolves argmax ties.

    Conditional leaf probabilities sum to one within each parent's columns.
    Hierarchical leaf logits are the raw child-head outputs in global leaf order.
    """

    layout: ClassLayout
    parent_probs: torch.Tensor
    leaf_probs: torch.Tensor
    conditional_leaf_probs: torch.Tensor
    leaf_logits: torch.Tensor
    parent_logits: torch.Tensor | None = None


def flat_distribution(logits: torch.Tensor, layout: ClassLayout) -> ClassifierOutput:
    leaf_probs = logits.softmax(dim=1)
    conditional = torch.empty_like(logits)
    marginals = []
    for branch in layout.children_by_parent:
        conditional[:, branch] = logits[:, branch].softmax(dim=1)
        marginals.append(leaf_probs[:, branch].sum(dim=1))
    return ClassifierOutput(layout, torch.stack(marginals, dim=1), leaf_probs, conditional, logits)


class FlatHead(nn.Module):
    def __init__(self, input_dim: int, layout: ClassLayout):
        super().__init__()
        self.layout = layout
        self.leaf_head = nn.Linear(input_dim, len(layout.subclasses.to_official))

    def forward(self, embeddings: torch.Tensor) -> ClassifierOutput:
        return flat_distribution(self.leaf_head(embeddings), self.layout)

    def loss(
        self, embeddings: torch.Tensor, parent_targets: torch.Tensor, leaf_targets: torch.Tensor
    ) -> torch.Tensor:
        return F.cross_entropy(self.leaf_head(embeddings), leaf_targets)


class HierarchicalHead(nn.Module):
    def __init__(self, input_dim: int, layout: ClassLayout):
        super().__init__()
        self.layout = layout
        self.parent_head = nn.Linear(input_dim, len(layout.superclasses.to_official))
        self.child_heads = nn.ModuleList(
            nn.Linear(input_dim, len(branch)) for branch in layout.children_by_parent
        )
        packed_leaves = [leaf for branch in layout.children_by_parent for leaf in branch]
        local_positions = [0] * len(packed_leaves)
        for branch in layout.children_by_parent:
            for position, leaf in enumerate(branch):
                local_positions[leaf] = position
        self.register_buffer("_leaf_order", torch.tensor(packed_leaves).argsort(), persistent=False)
        self.register_buffer("_leaf_parents", torch.tensor(layout.parent_by_child), persistent=False)
        self.register_buffer("_local_positions", torch.tensor(local_positions), persistent=False)

    def forward(self, embeddings: torch.Tensor) -> ClassifierOutput:
        parent_logits = self.parent_head(embeddings)
        parent_probs = parent_logits.softmax(dim=1)
        blocks = [head(embeddings) for head in self.child_heads]
        leaf_logits = torch.cat(blocks, dim=1)[:, self._leaf_order]
        conditional = torch.cat([block.softmax(dim=1) for block in blocks], dim=1)[:, self._leaf_order]
        leaf_probs = parent_probs[:, self._leaf_parents] * conditional
        return ClassifierOutput(
            self.layout, parent_probs, leaf_probs, conditional, leaf_logits, parent_logits
        )

    def loss(
        self, embeddings: torch.Tensor, parent_targets: torch.Tensor, leaf_targets: torch.Tensor
    ) -> torch.Tensor:
        parent_loss = F.cross_entropy(self.parent_head(embeddings), parent_targets)
        local_targets = self._local_positions[leaf_targets]
        child_loss = embeddings.new_zeros(())
        for parent, head in enumerate(self.child_heads):
            rows = parent_targets == parent
            if rows.any():
                child_loss = child_loss + F.cross_entropy(
                    head(embeddings[rows]), local_targets[rows], reduction="sum"
                )
        return parent_loss + child_loss / len(embeddings)


def fit_heads(
    features: FeatureBatch,
    hierarchy: CourseHierarchy,
    split: SplitManifest,
    *,
    head_seed: int,
    epochs: int = 20,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    device: str = "cpu",
) -> tuple[FlatHead, HierarchicalHead]:
    """Fit both heads on the ordered cached fit examples of one split."""
    image_ids = features.image_ids
    if (
        not image_ids
        or features.embeddings.ndim != 2
        or len(image_ids) != len(features.embeddings)
        or len(set(image_ids)) != len(image_ids)
    ):
        raise ValueError("Fit features require one embedding row per distinct image ID")
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive")
    fit_images = {row.image.image_id: row.image for row in split.rows if row.role == "fit"}
    if any(image_id not in fit_images for image_id in image_ids):
        raise ValueError("Head training features must come from fit rows in this split")

    layout = ClassLayout.from_split(hierarchy, split)
    records = [fit_images[image_id] for image_id in image_ids]
    parent_targets = torch.tensor(
        [layout.superclasses.to_dense[record.superclass_index] for record in records],
        dtype=torch.long,
        device=device,
    )
    leaf_targets = torch.tensor(
        [layout.subclasses.to_dense[record.subclass_index] for record in records],
        dtype=torch.long,
        device=device,
    )
    embeddings = features.embeddings.detach().to(device)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(head_seed)
        flat = FlatHead(embeddings.shape[1], layout).to(device)
        hierarchical = HierarchicalHead(embeddings.shape[1], layout).to(device)
    optimizer = torch.optim.AdamW(
        [*flat.parameters(), *hierarchical.parameters()],
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    order = torch.Generator(device="cpu").manual_seed(head_seed)
    for _ in range(epochs):
        permutation = torch.randperm(len(records), generator=order, device="cpu").to(device)
        for batch in permutation.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            inputs, parents, leaves = embeddings[batch], parent_targets[batch], leaf_targets[batch]
            loss = flat.loss(inputs, parents, leaves) + hierarchical.loss(inputs, parents, leaves)
            loss.backward()
            optimizer.step()
    return flat.eval(), hierarchical.eval()


class CLIPZeroShot(nn.Module):
    def __init__(self, layout: ClassLayout, text_embeddings: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        self.layout = layout
        self.register_buffer("text_embeddings", text_embeddings)
        self.register_buffer("scale", scale)

    @classmethod
    def from_split(
        cls,
        backbone: FrozenBackbone,
        hierarchy: CourseHierarchy,
        split: SplitManifest,
        *,
        model_name: str,
        prompt_template: str,
    ) -> "CLIPZeroShot":
        import open_clip

        layout = ClassLayout.from_split(hierarchy, split)
        prompts = [
            prompt_template.format(label=hierarchy.subclass_names[leaf].split(",", 1)[0].strip())
            for leaf in layout.subclasses.to_official
        ]
        tokenize = open_clip.get_tokenizer(model_name)
        backbone.model.eval()
        with torch.inference_mode():
            tokens = tokenize(prompts).to(backbone.device)
            text = backbone.model.encode_text(tokens, normalize=True).to("cpu", dtype=torch.float32)
            scale = backbone.model.logit_scale.exp().to("cpu", dtype=torch.float32)
        with torch.inference_mode(False):
            return cls(layout, text.clone(), scale.clone())

    def forward(self, embeddings: torch.Tensor) -> ClassifierOutput:
        images = F.normalize(embeddings.to(self.text_embeddings), dim=1)
        return flat_distribution(self.scale * (images @ self.text_embeddings.T), self.layout)
