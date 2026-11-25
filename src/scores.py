"""Closed-set routing and raw novelty scores over the retained hierarchy."""

from dataclasses import dataclass
from typing import Literal

import torch

from src.heads import ClassifierOutput


type ClassifierKind = Literal["flat", "hierarchical", "clip-zero-shot"]
type Score = Literal["msp", "energy"]
type Scope = Literal["global", "within-parent"]


@dataclass(frozen=True)
class Routing:
    """Dense known-label indices and the parent score before any rejection."""

    parent_index: torch.Tensor
    child_index: torch.Tensor
    parent_score: torch.Tensor


def route_parent(output: ClassifierOutput) -> Routing:
    """Route by the parent marginal, then pick a child of that parent."""
    confidence, parent_index = output.parent_probs.max(dim=1)
    parent_by_child = torch.tensor(output.layout.parent_by_child, device=parent_index.device)
    inside_parent = parent_by_child == parent_index.unsqueeze(1)
    conditional = output.conditional_leaf_probs.masked_fill(~inside_parent, -torch.inf)
    return Routing(parent_index, conditional.argmax(dim=1), 1 - confidence)


@dataclass(frozen=True)
class ChildScores:
    """Scores for every example before either novelty gate."""

    global_score: torch.Tensor
    within_parent: torch.Tensor

    def select(self, scope: Scope, parent_index: torch.Tensor) -> torch.Tensor:
        if scope == "global":
            return self.global_score
        if scope == "within-parent":
            return self.within_parent.gather(1, parent_index.unsqueeze(1)).squeeze(1)
        raise ValueError(f"Unsupported child score scope: {scope!r}")


def prepare_energy_logits(output: ClassifierOutput, classifier_kind: ClassifierKind) -> torch.Tensor:
    """Prepare one raw-logit vector for global and restricted logsumexp."""
    logits = output.leaf_logits
    if classifier_kind == "clip-zero-shot":
        return logits
    if classifier_kind == "flat":
        return logits - logits.mean(dim=1, keepdim=True)
    if classifier_kind != "hierarchical":
        raise ValueError(f"Unsupported classifier kind: {classifier_kind!r}")
    if output.parent_logits is None:
        raise ValueError("Hierarchical energy requires raw parent logits")

    parents = output.parent_logits - output.parent_logits.mean(dim=1, keepdim=True)
    energy_logits = torch.empty_like(logits)
    for parent, branch in enumerate(output.layout.children_by_parent):
        children = logits[:, branch]
        centered_children = children - children.mean(dim=1, keepdim=True)
        energy_logits[:, branch] = parents[:, parent : parent + 1] + centered_children
    return energy_logits


def score_children(
    output: ClassifierOutput, *, classifier_kind: ClassifierKind, score: Score
) -> ChildScores:
    """Compute global scores and one column per candidate parent in layout order."""
    branches = output.layout.children_by_parent
    if score == "msp":
        global_score = 1 - output.leaf_probs.amax(dim=1)
        within = [1 - output.conditional_leaf_probs[:, branch].amax(dim=1) for branch in branches]
    elif score == "energy":
        logits = prepare_energy_logits(output, classifier_kind)
        global_score = -torch.logsumexp(logits, dim=1)
        within = [-torch.logsumexp(logits[:, branch], dim=1) for branch in branches]
    else:
        raise ValueError(f"Unsupported child novelty score: {score!r}")
    return ChildScores(global_score, torch.stack(within, dim=1))
