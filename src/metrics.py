"""Metrics over labeled research splits and the course competition label spaces."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from sklearn.metrics import roc_auc_score

from src.calibrate import GateThreshold, HardPredictions, OpenSetProbabilities
from src.data.course import ImageRecord, NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID
from src.heads import ClassLayout
from src.scores import Routing


type Decoder = Literal["parent-first", "marginal-argmax"]


@dataclass(frozen=True)
class CohortCounts:
    """Zero means an empty cohort. None means its labels are unavailable."""

    a: int | None
    b: int | None
    c: int | None


@dataclass(frozen=True)
class ResearchMetrics:
    counts: CohortCounts
    child_sfr: float | None
    child_auroc: float | None
    parent_sfr: float | None
    parent_auroc: float | None
    parent_accuracy_a: float | None
    parent_accuracy_b: float | None
    routed_child_accuracy_a: float | None
    parent_validation_acceptance: float | None
    child_validation_acceptance: float | None
    joint_known_acceptance: float | None


@dataclass(frozen=True)
class ClassificationMetrics:
    overall_accuracy: float | None = None
    seen_accuracy: float | None = None
    unseen_accuracy: float | None = None
    cross_entropy: float | None = None
    seen_support: int | None = None
    unseen_support: int | None = None


@dataclass(frozen=True)
class CompetitionMetrics:
    decoder: Decoder
    counts: CohortCounts
    parent: ClassificationMetrics
    leaf: ClassificationMetrics


def _known_or_novel(label: int | None, known: dict[int, int], novel_id: int) -> int | None:
    if label is None or label in known:
        return label
    return novel_id


def _label_tensor(labels: list[int | None]) -> torch.Tensor | None:
    if any(label is None for label in labels):
        return None
    return torch.tensor(labels, dtype=torch.long, device="cpu")


def _targets(
    records: Sequence[ImageRecord], layout: ClassLayout
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    parents = [
        _known_or_novel(record.superclass_index, layout.superclasses.to_dense, NOVEL_SUPERCLASS_ID)
        for record in records
    ]
    leaves = [
        NOVEL_SUBCLASS_ID
        if parent == NOVEL_SUPERCLASS_ID
        else _known_or_novel(record.subclass_index, layout.subclasses.to_dense, NOVEL_SUBCLASS_ID)
        for record, parent in zip(records, parents, strict=True)
    ]
    return _label_tensor(parents), _label_tensor(leaves)


def _cohort_masks(
    parents: torch.Tensor | None, leaves: torch.Tensor | None
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    a = leaves != NOVEL_SUBCLASS_ID if leaves is not None else None
    c = parents == NOVEL_SUPERCLASS_ID if parents is not None else None
    b = ~a & ~c if a is not None and c is not None else None
    return a, b, c


def _count(mask: torch.Tensor | None) -> int | None:
    return int(mask.sum().item()) if mask is not None else None


def _row_vector(values: torch.Tensor | None, size: int, name: str) -> torch.Tensor | None:
    if values is None:
        return None
    if values.shape != (size,):
        raise ValueError(f"{name} must have one value per evaluation record")
    return values.detach().cpu()


def _label_ids(indices: torch.Tensor, ids: tuple[int, ...]) -> torch.Tensor:
    return torch.tensor(ids, dtype=torch.long, device="cpu")[indices]


def _correct(
    predictions: torch.Tensor | None, targets: torch.Tensor | None
) -> torch.Tensor | None:
    return predictions == targets if predictions is not None and targets is not None else None


def _rate(outcomes: torch.Tensor | None, cohort: torch.Tensor | None) -> float | None:
    if outcomes is None or cohort is None:
        return None
    observed = outcomes[cohort]
    return int(observed.sum().item()) / observed.numel() if observed.numel() else None


def _auroc(
    scores: torch.Tensor | None, positives: torch.Tensor | None, negatives: torch.Tensor | None
) -> float | None:
    if scores is None or positives is None or negatives is None:
        return None
    if not positives.any() or not negatives.any():
        return None
    included = positives | negatives
    return float(roc_auc_score(positives[included].numpy(), scores[included].double().numpy()))


def research_metrics(
    records: Sequence[ImageRecord],
    layout: ClassLayout,
    routing: Routing,
    *,
    child_scores: torch.Tensor | None = None,
    parent_threshold: GateThreshold | None = None,
    child_threshold: GateThreshold | None = None,
) -> ResearchMetrics:
    """Score labeled rows in the same order as routing and the raw child scores."""
    size = len(records)
    parents, leaves = _targets(records, layout)
    a, b, c = _cohort_masks(parents, leaves)
    parent_scores = _row_vector(routing.parent_score, size, "Parent scores")
    child_scores = _row_vector(child_scores, size, "Child scores")
    parent_route = _row_vector(routing.parent_index, size, "Routed parents")
    child_route = _row_vector(routing.child_index, size, "Routed children")
    parent_correct = _correct(_label_ids(parent_route, layout.superclasses.to_official), parents)
    child_correct = _correct(_label_ids(child_route, layout.subclasses.to_official), leaves)

    parent_accepted = parent_threshold.accept(parent_scores) if parent_threshold is not None else None
    child_accepted = (
        child_threshold.accept(child_scores)
        if child_threshold is not None and child_scores is not None else None
    )
    joint_accepted = (
        parent_accepted & child_accepted
        if parent_accepted is not None and child_accepted is not None else None
    )
    return ResearchMetrics(
        counts=CohortCounts(_count(a), _count(b), _count(c)),
        child_sfr=_rate(child_accepted, b),
        child_auroc=_auroc(child_scores, b, a),
        parent_sfr=_rate(parent_accepted, c),
        parent_auroc=_auroc(parent_scores, c, ~c if c is not None else None),
        parent_accuracy_a=_rate(parent_correct, a),
        parent_accuracy_b=_rate(parent_correct, b),
        routed_child_accuracy_a=_rate(child_correct, a),
        parent_validation_acceptance=(
            parent_threshold.validation_acceptance if parent_threshold is not None else None
        ),
        child_validation_acceptance=(
            child_threshold.validation_acceptance if child_threshold is not None else None
        ),
        joint_known_acceptance=_rate(joint_accepted, a),
    )


def _probability_matrix(
    matrix: torch.Tensor, ids: tuple[int, ...], size: int
) -> torch.Tensor:
    if matrix.shape != (size, len(ids)):
        raise ValueError("Probability rows and columns must match the record count and class IDs")
    return matrix.detach().cpu()


def _cross_entropy(
    targets: torch.Tensor, probabilities: torch.Tensor | None, ids: tuple[int, ...]
) -> float | None:
    if probabilities is None or targets.numel() == 0:
        return None
    by_id = {label: column for column, label in enumerate(ids)}
    try:
        columns = [by_id[label] for label in targets.tolist()]
    except KeyError as error:
        raise ValueError(f"Missing probability column for target ID {error.args[0]}") from error
    true_probabilities = probabilities[torch.arange(len(columns), device="cpu"), columns]
    return float(-true_probabilities.double().log().mean().item())


def _classification_metrics(
    targets: torch.Tensor | None,
    predictions: torch.Tensor | None,
    probabilities: torch.Tensor | None,
    ids: tuple[int, ...],
    novel_id: int,
) -> ClassificationMetrics:
    if targets is None:
        return ClassificationMetrics()
    correct = _correct(predictions, targets)
    seen = targets != novel_id
    unseen = ~seen
    return ClassificationMetrics(
        overall_accuracy=_rate(correct, torch.ones_like(seen)),
        seen_accuracy=_rate(correct, seen),
        unseen_accuracy=_rate(correct, unseen),
        cross_entropy=_cross_entropy(targets, probabilities, ids),
        seen_support=_count(seen),
        unseen_support=_count(unseen),
    )


def competition_metrics(
    records: Sequence[ImageRecord],
    layout: ClassLayout,
    *,
    decoder: Decoder,
    hard_predictions: HardPredictions | None = None,
    probabilities: OpenSetProbabilities | None = None,
) -> CompetitionMetrics:
    """Evaluate official IDs and local mean categorical cross-entropy for labeled rows."""
    size = len(records)
    parents, leaves = _targets(records, layout)
    a, b, c = _cohort_masks(parents, leaves)
    parent_columns = leaf_columns = ()
    parent_probs = leaf_probs = parent_predictions = leaf_predictions = None
    if probabilities is not None:
        parent_columns, leaf_columns = probabilities.parent_ids, probabilities.leaf_ids
        parent_probs = _probability_matrix(probabilities.parent_probs, parent_columns, size)
        leaf_probs = _probability_matrix(probabilities.leaf_probs, leaf_columns, size)
    if decoder == "parent-first":
        if hard_predictions is not None:
            parent_predictions = _row_vector(hard_predictions.parent_ids, size, "Predicted parents")
            leaf_predictions = _row_vector(hard_predictions.leaf_ids, size, "Predicted children")
    elif decoder == "marginal-argmax":
        if parent_probs is not None:
            parent_predictions = _label_ids(parent_probs.argmax(dim=1), parent_columns)
        if leaf_probs is not None:
            leaf_predictions = _label_ids(leaf_probs.argmax(dim=1), leaf_columns)
    else:
        raise ValueError(f"Unsupported competition decoder: {decoder!r}")

    return CompetitionMetrics(
        decoder=decoder,
        counts=CohortCounts(_count(a), _count(b), _count(c)),
        parent=_classification_metrics(
            parents, parent_predictions, parent_probs, parent_columns, NOVEL_SUPERCLASS_ID
        ),
        leaf=_classification_metrics(
            leaves, leaf_predictions, leaf_probs, leaf_columns, NOVEL_SUBCLASS_ID
        ),
    )
