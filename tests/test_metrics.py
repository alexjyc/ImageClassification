import math

import pytest
import torch

from src.calibrate import OpenSetProbabilities, decode_predictions, fit_threshold
from src.data.course import ImageRecord, LabelIndex
from src.heads import ClassLayout
from src.scores import Routing


@pytest.fixture
def layout():
    return ClassLayout(
        superclasses=LabelIndex.from_ids({0, 2}),
        subclasses=LabelIndex.from_ids({4, 16, 33, 56}),
        parent_by_child=(0, 1, 0, 1),
        children_by_parent=((0, 2), (1, 3)),
    )


@pytest.fixture
def research_inputs():
    records = [
        ImageRecord("train", "a0.jpg", 0, 4),
        ImageRecord("train", "a1.jpg", 2, 56),
        ImageRecord("train", "a2.jpg", 2, 16),
        ImageRecord("train", "b0.jpg", 2, 9),
        ImageRecord("train", "b1.jpg", 0, 8),
        ImageRecord("train", "c0.jpg", 1, 19),
        ImageRecord("train", "c1.jpg", 1, 20),
    ]
    routing = Routing(
        parent_index=torch.tensor([0, 0, 1, 0, 0, 1, 0]),
        child_index=torch.tensor([0, 2, 1, 0, 2, 3, 0]),
        parent_score=torch.tensor([0.375, 0.125, 0.25, 0.5, 0.125, 0.5, 0.25]),
    )
    child_scores = torch.tensor([0.125, 0.375, 0.25, 0.25, 0.5, -1.0, 1.0])
    return records, routing, child_scores


def test_research_gates_score_each_novel_cohort_before_other_gate(layout, research_inputs):
    from src.metrics import research_metrics

    records, routing, child_scores = research_inputs
    parent_threshold = fit_threshold(torch.tensor([0.0] * 18 + [0.25, 0.5]))
    child_threshold = fit_threshold(torch.tensor([0.0] * 18 + [0.25, 0.25]))

    metrics = research_metrics(
        records, layout, routing, child_scores=child_scores,
        parent_threshold=parent_threshold, child_threshold=child_threshold,
    )

    assert (metrics.counts.a, metrics.counts.b, metrics.counts.c) == (3, 2, 2)
    # B's only child acceptance is a tie from a row rejected by the parent.
    assert metrics.child_sfr == 0.5
    # C's only parent acceptance is a tie from a row rejected by the child.
    assert metrics.parent_sfr == 0.5
    assert metrics.parent_validation_acceptance == 0.95
    assert metrics.child_validation_acceptance == 1.0
    assert metrics.joint_known_acceptance == pytest.approx(1 / 3)


def test_research_auroc_uses_raw_scores_and_counts_ties(layout, research_inputs):
    from src.metrics import research_metrics

    records, routing, child_scores = research_inputs
    metrics = research_metrics(records, layout, routing, child_scores=child_scores)

    # Compare B to A (4 wins and 1 tie over 6 pairs) and C to A+B (6 wins and 2 ties over 10).
    assert metrics.child_auroc == pytest.approx(0.75)
    assert metrics.parent_auroc == pytest.approx(0.7)
    assert metrics.child_sfr is None
    assert metrics.parent_sfr is None
    assert metrics.parent_validation_acceptance is None
    assert metrics.child_validation_acceptance is None
    assert metrics.joint_known_acceptance is None


def test_research_accuracy_uses_closed_set_routing_before_rejection(layout, research_inputs):
    from src.metrics import research_metrics

    records, routing, child_scores = research_inputs
    reject_all = fit_threshold(torch.tensor([-2.0]))
    metrics = research_metrics(
        records, layout, routing, child_scores=child_scores,
        parent_threshold=reject_all, child_threshold=reject_all,
    )

    assert metrics.parent_accuracy_a == pytest.approx(2 / 3)
    assert metrics.parent_accuracy_b == 0.5
    assert metrics.routed_child_accuracy_a == pytest.approx(2 / 3)


@pytest.mark.parametrize("labeled", [True, False])
def test_research_distinguishes_empty_cohorts_from_withheld_targets(layout, labeled):
    from src.metrics import research_metrics

    record = ImageRecord("train", "a.jpg", 0, 4) if labeled else ImageRecord("test", "a.jpg")
    routing = Routing(torch.tensor([0]), torch.tensor([0]), torch.tensor([0.25]))
    threshold = fit_threshold(torch.tensor([0.25]))
    metrics = research_metrics(
        [record], layout, routing, child_scores=torch.tensor([0.25]),
        parent_threshold=threshold, child_threshold=threshold,
    )

    assert (metrics.counts.a, metrics.counts.b, metrics.counts.c) == (
        (1, 0, 0) if labeled else (None, None, None)
    )
    assert metrics.parent_accuracy_a == (1.0 if labeled else None)
    assert metrics.routed_child_accuracy_a == (1.0 if labeled else None)
    assert metrics.joint_known_acceptance == (1.0 if labeled else None)
    assert metrics.parent_accuracy_b is None
    assert metrics.child_sfr is None
    assert metrics.parent_sfr is None
    assert metrics.child_auroc is None
    assert metrics.parent_auroc is None
    assert metrics.parent_validation_acceptance == 1.0
    assert metrics.child_validation_acceptance == 1.0


@pytest.fixture
def competition_inputs(layout):
    records = [
        ImageRecord("train", "a.jpg", 0, 4),
        ImageRecord("train", "b.jpg", 2, 9),
        ImageRecord("train", "c.jpg", 1, 19),
    ]
    routing = Routing(
        torch.tensor([0, 1, 0]), torch.tensor([0, 1, 2]), torch.tensor([0.125, 0.125, 0.5])
    )
    hard_predictions = decode_predictions(
        layout, routing, torch.tensor([0.125, 0.5, 0.125]),
        parent_threshold=fit_threshold(torch.tensor([0.25])),
        child_threshold=fit_threshold(torch.tensor([0.25])),
    )
    probabilities = OpenSetProbabilities(
        parent_ids=(3, 2, 0),
        leaf_ids=(87, 56, 4, 16, 33),
        parent_probs=torch.tensor([[0.10, 0.35, 0.55], [0.05, 0.45, 0.50], [0.20, 0.30, 0.50]]),
        leaf_probs=torch.tensor([
            [0.30, 0.15, 0.20, 0.15, 0.20],
            [0.45, 0.10, 0.20, 0.15, 0.10],
            [0.60, 0.10, 0.10, 0.10, 0.10],
        ]),
    )
    return records, hard_predictions, probabilities


@pytest.mark.parametrize("decoder", ["parent-first", "marginal-argmax"])
def test_competition_decoder_accuracy_and_true_label_cross_entropy(layout, competition_inputs, decoder):
    from src.metrics import competition_metrics

    records, hard_predictions, probabilities = competition_inputs
    metrics = competition_metrics(
        records, layout, decoder=decoder, hard_predictions=hard_predictions,
        probabilities=probabilities,
    )

    assert metrics.decoder == decoder
    assert (metrics.counts.a, metrics.counts.b, metrics.counts.c) == (1, 1, 1)
    assert (metrics.parent.seen_support, metrics.parent.unseen_support) == (2, 1)
    assert (metrics.leaf.seen_support, metrics.leaf.unseen_support) == (1, 2)
    assert metrics.parent.cross_entropy == pytest.approx(-math.log(0.55 * 0.45 * 0.20) / 3)
    assert metrics.leaf.cross_entropy == pytest.approx(-math.log(0.20 * 0.45 * 0.60) / 3)
    if decoder == "parent-first":
        assert metrics.parent.overall_accuracy == 1.0
        assert metrics.parent.seen_accuracy == 1.0
        assert metrics.parent.unseen_accuracy == 1.0
        assert metrics.leaf.overall_accuracy == 1.0
        assert metrics.leaf.seen_accuracy == 1.0
        assert metrics.leaf.unseen_accuracy == 1.0
    else:
        assert metrics.parent.overall_accuracy == pytest.approx(1 / 3)
        assert metrics.parent.seen_accuracy == 0.5
        assert metrics.parent.unseen_accuracy == 0.0
        assert metrics.leaf.overall_accuracy == pytest.approx(2 / 3)
        assert metrics.leaf.seen_accuracy == 0.0
        assert metrics.leaf.unseen_accuracy == 1.0


def test_competition_optional_inputs_and_zero_support(layout, competition_inputs):
    from src.metrics import competition_metrics

    records, hard_predictions, probabilities = competition_inputs
    hard_only = competition_metrics(
        records, layout, decoder="parent-first", hard_predictions=hard_predictions,
    )
    assert hard_only.parent.overall_accuracy == 1.0
    assert hard_only.leaf.overall_accuracy == 1.0
    assert hard_only.parent.cross_entropy is None
    assert hard_only.leaf.cross_entropy is None

    probs_only = competition_metrics(
        records, layout, decoder="parent-first", probabilities=probabilities,
    )
    assert probs_only.parent.overall_accuracy is None
    assert probs_only.leaf.overall_accuracy is None
    assert probs_only.leaf.cross_entropy == pytest.approx(-math.log(0.20 * 0.45 * 0.60) / 3)

    seen_only = competition_metrics(
        records[:1], layout, decoder="marginal-argmax", probabilities=OpenSetProbabilities(
            (3, 2, 0), (87, 56, 4, 16, 33),
            torch.tensor([[0.1, 0.0, 0.9]]), torch.tensor([[0.3, 0.0, 0.0, 0.0, 0.7]]),
        ),
    )
    assert seen_only.parent.unseen_support == seen_only.leaf.unseen_support == 0
    assert seen_only.parent.unseen_accuracy is seen_only.leaf.unseen_accuracy is None
    assert seen_only.leaf.cross_entropy == math.inf

    withheld = competition_metrics([ImageRecord("test", "a.jpg")], layout, decoder="parent-first")
    assert (withheld.counts.a, withheld.counts.b, withheld.counts.c) == (None, None, None)
    assert withheld.parent.seen_support is withheld.leaf.unseen_support is None
    assert withheld.parent.overall_accuracy is withheld.leaf.cross_entropy is None
