"""Known-validation gates and probability composition for open-set predictions."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from typing import TYPE_CHECKING

import torch

from src.data.course import NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID

if TYPE_CHECKING:
    from src.heads import ClassifierOutput, ClassLayout
    from src.scores import Routing


@dataclass(frozen=True)
class GateThreshold:
    value: float
    validation_acceptance: float
    support: int

    def accept(self, scores: torch.Tensor) -> torch.Tensor:
        return scores <= self.value


def fit_threshold(known_scores: torch.Tensor) -> GateThreshold | None:
    """Fit one gate to accept at least 95% of its known validation scores."""
    if known_scores.ndim != 1 or not known_scores.isfinite().all():
        raise ValueError("Known validation scores must be a finite one-dimensional tensor")
    support = known_scores.numel()
    if not support:
        return None
    index = ceil(0.95 * support) - 1
    value = float(known_scores.sort().values[index].item())
    accepted = (known_scores <= value).count_nonzero().item()
    return GateThreshold(value, accepted / support, support)


@dataclass(frozen=True)
class HardPredictions:
    parent_ids: torch.Tensor | None
    leaf_ids: torch.Tensor | None
    parent_accepted: torch.Tensor | None
    child_accepted: torch.Tensor | None


def decode_predictions(
    layout: ClassLayout,
    routing: Routing,
    child_scores: torch.Tensor,
    *,
    parent_threshold: GateThreshold | None,
    child_threshold: GateThreshold | None,
) -> HardPredictions:
    """Record both gates independently and decode official IDs parent-first."""
    parent_accepted = (
        parent_threshold.accept(routing.parent_score) if parent_threshold is not None else None
    )
    child_accepted = child_threshold.accept(child_scores) if child_threshold is not None else None

    parent_ids = leaf_ids = None
    if parent_accepted is not None:
        parents = torch.tensor(layout.superclasses.to_official, device=routing.parent_index.device)
        parent_ids = parents[routing.parent_index].masked_fill(
            ~parent_accepted, NOVEL_SUPERCLASS_ID
        )
        if child_accepted is not None:
            leaves = torch.tensor(layout.subclasses.to_official, device=routing.child_index.device)
            accepted = parent_accepted & child_accepted
            leaf_ids = leaves[routing.child_index].masked_fill(~accepted, NOVEL_SUBCLASS_ID)

    return HardPredictions(parent_ids, leaf_ids, parent_accepted, child_accepted)


@dataclass(frozen=True)
class OpenSetProbabilities:
    parent_ids: tuple[int, ...]
    leaf_ids: tuple[int, ...]
    parent_probs: torch.Tensor
    leaf_probs: torch.Tensor


def compose_probabilities(
    output: ClassifierOutput, q_super: torch.Tensor, q_child: torch.Tensor
) -> OpenSetProbabilities:
    """Extend known distributions with one novel class at each level.

    q_super has one probability per row. q_child follows the known parent columns.
    """
    if q_super.shape != output.parent_probs.shape[:1] or q_child.shape != output.parent_probs.shape:
        raise ValueError("Expected one q_super per row and one q_child per row and known parent")
    for probabilities in (q_super, q_child):
        if not ((0 <= probabilities) & (probabilities <= 1)).all():
            raise ValueError("Novelty probabilities must be finite and between zero and one")

    layout = output.layout
    device = output.parent_probs.device
    novel_parent = q_super.to(device)[:, None]
    q_child = q_child.to(device)
    known_parents = (1 - novel_parent) * output.parent_probs
    known_child_mass = known_parents * (1 - q_child)
    known_leaves = known_child_mass[:, layout.parent_by_child] * output.conditional_leaf_probs
    novel_leaf = novel_parent + (known_parents * q_child).sum(dim=1, keepdim=True)
    return OpenSetProbabilities(
        (*layout.superclasses.to_official, NOVEL_SUPERCLASS_ID),
        (*layout.subclasses.to_official, NOVEL_SUBCLASS_ID),
        torch.cat((known_parents, novel_parent), dim=1),
        torch.cat((known_leaves, novel_leaf), dim=1),
    )
