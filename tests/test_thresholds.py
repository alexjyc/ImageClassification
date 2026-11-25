import pytest
import torch

from src.calibrate import compose_probabilities, decode_predictions, fit_threshold
from src.data.course import LabelIndex, NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID
from src.heads import ClassLayout, flat_distribution
from src.scores import Routing


@pytest.fixture
def layout():
    return ClassLayout(
        LabelIndex.from_ids({0, 2}),
        LabelIndex.from_ids({4, 16, 33, 56}),
        (0, 1, 0, 1),
        ((0, 2), (1, 3)),
    )


@pytest.mark.parametrize(
    ("scores", "expected_value", "expected_acceptance"),
    [
        (torch.arange(100.0).flip(0), 94.0, 0.95),
        (torch.arange(19.0), 18.0, 1.0),
        (torch.tensor([0.0] * 94 + [1.0] * 4 + [2.0] * 2), 1.0, 0.98),
    ],
)
def test_threshold_is_the_smallest_score_accepting_at_least_95_percent(
    scores, expected_value, expected_acceptance
):
    threshold = fit_threshold(scores)

    assert threshold.value == expected_value
    assert threshold.support == len(scores)
    assert threshold.validation_acceptance == expected_acceptance
    assert threshold.accept(torch.tensor([expected_value, expected_value + 1])).tolist() == [
        True, False,
    ]


def test_threshold_is_unavailable_without_known_validation():
    assert fit_threshold(torch.empty(0)) is None


@pytest.mark.parametrize("scores", [
    torch.zeros(2, 1),
    torch.empty(0, 2),
    torch.tensor([0.0, float("nan")]),
    torch.tensor([0.0, float("inf")]),
    torch.tensor([0.0, float("-inf")]),
])
def test_threshold_requires_one_finite_score_per_known_validation_row(scores):
    with pytest.raises(ValueError):
        fit_threshold(scores)


def test_parent_and_child_thresholds_use_all_known_scores_independently(layout):
    parent_scores = torch.arange(100.0) / 200
    child_scores = parent_scores.roll(5)
    routing = Routing(
        parent_index=torch.zeros(100, dtype=torch.long),
        child_index=torch.zeros(100, dtype=torch.long),
        parent_score=parent_scores,
    )
    parent_threshold = fit_threshold(parent_scores)
    child_threshold = fit_threshold(child_scores)
    decoded = decode_predictions(
        layout, routing, child_scores,
        parent_threshold=parent_threshold, child_threshold=child_threshold,
    )

    assert parent_threshold.validation_acceptance == child_threshold.validation_acceptance == 0.95
    assert decoded.parent_accepted.sum().item() == decoded.child_accepted.sum().item() == 95
    assert (decoded.parent_accepted & decoded.child_accepted).sum().item() == 90
    assert (decoded.leaf_ids != NOVEL_SUBCLASS_ID).sum().item() == 90


@pytest.fixture
def gate_inputs():
    routing = Routing(
        parent_index=torch.tensor([1, 0, 1, 1]),
        child_index=torch.tensor([3, 2, 1, 1]),
        parent_score=torch.tensor([0.125, 0.375, 0.25, 0.375]),
    )
    return routing, torch.tensor([0.5, 0.25, 0.75, 0.75])


def test_decoder_maps_official_ids_parent_first(layout, gate_inputs):
    routing, child_scores = gate_inputs
    decoded = decode_predictions(
        layout, routing, child_scores,
        parent_threshold=fit_threshold(torch.tensor([0.25])),
        child_threshold=fit_threshold(torch.tensor([0.5])),
    )

    assert decoded.parent_ids.tolist() == [2, NOVEL_SUPERCLASS_ID, 2, NOVEL_SUPERCLASS_ID]
    assert decoded.leaf_ids.tolist() == [56] + [NOVEL_SUBCLASS_ID] * 3
    assert decoded.parent_accepted.tolist() == [True, False, True, False]
    assert decoded.child_accepted.tolist() == [True, True, False, False]


@pytest.mark.parametrize(
    ("has_parent", "has_child"), [(True, False), (False, True), (False, False)]
)
def test_missing_threshold_marks_only_dependent_outputs_unavailable(
    layout, gate_inputs, has_parent, has_child
):
    routing, child_scores = gate_inputs
    decoded = decode_predictions(
        layout, routing, child_scores,
        parent_threshold=fit_threshold(torch.tensor([0.25])) if has_parent else None,
        child_threshold=fit_threshold(torch.tensor([0.5])) if has_child else None,
    )

    if has_parent:
        assert decoded.parent_ids.tolist() == [2, NOVEL_SUPERCLASS_ID, 2, NOVEL_SUPERCLASS_ID]
        assert decoded.parent_accepted.tolist() == [True, False, True, False]
    else:
        assert decoded.parent_ids is None
        assert decoded.parent_accepted is None
    if has_child:
        assert decoded.child_accepted.tolist() == [True, True, False, False]
    else:
        assert decoded.child_accepted is None
    assert decoded.leaf_ids is None


def test_composition_allocates_novel_leaf_mass_from_both_gates(layout):
    output = flat_distribution(torch.tensor([[3.0, 3.0, 3.0, 1.0]]).log().repeat(4, 1), layout)
    probabilities = compose_probabilities(
        output,
        torch.tensor([0.2, 0.0, 1.0, 0.0]),
        torch.tensor([[0.25, 0.5], [0.0, 0.0], [0.25, 0.5], [1.0, 1.0]]),
    )

    assert probabilities.parent_ids == (0, 2, NOVEL_SUPERCLASS_ID)
    assert probabilities.leaf_ids == (4, 16, 33, 56, NOVEL_SUBCLASS_ID)
    torch.testing.assert_close(probabilities.parent_probs, torch.tensor([
        [0.48, 0.32, 0.2], [0.6, 0.4, 0.0], [0.0, 0.0, 1.0], [0.6, 0.4, 0.0],
    ]))
    torch.testing.assert_close(probabilities.leaf_probs, torch.tensor([
        [0.18, 0.12, 0.18, 0.04, 0.48],
        [0.3, 0.3, 0.3, 0.1, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0, 1.0],
    ]))
    torch.testing.assert_close(probabilities.parent_probs.sum(dim=1), torch.ones(4))
    torch.testing.assert_close(probabilities.leaf_probs.sum(dim=1), torch.ones(4))


def test_composition_preserves_full_course_numeric_column_order():
    layout = ClassLayout(
        LabelIndex.from_ids(set(range(3))),
        LabelIndex.from_ids(set(range(87))),
        (0,) * 29 + (1,) * 29 + (2,) * 29,
        (tuple(range(29)), tuple(range(29, 58)), tuple(range(58, 87))),
    )
    probabilities = compose_probabilities(
        flat_distribution(torch.zeros(1, 87), layout),
        torch.tensor([0.25]),
        torch.tensor([[0.0, 0.5, 1.0]]),
    )

    assert probabilities.parent_ids == tuple(range(4))
    assert probabilities.leaf_ids == tuple(range(88))
    torch.testing.assert_close(probabilities.parent_probs, torch.full((1, 4), 0.25))
    expected_leaf = [1 / 116] * 29 + [1 / 232] * 29 + [0.0] * 29 + [0.625]
    torch.testing.assert_close(probabilities.leaf_probs, torch.tensor([expected_leaf]))


def test_composition_requires_one_child_novelty_probability_per_row_and_parent(layout):
    output = flat_distribution(torch.zeros(2, 4), layout)
    with pytest.raises(ValueError):
        compose_probabilities(output, torch.zeros(2), torch.zeros(2))
    with pytest.raises(ValueError):
        compose_probabilities(output, torch.zeros(2, 1), torch.zeros(2, 2))


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -0.01, 1.01])
@pytest.mark.parametrize("parent_gate", [True, False])
def test_composition_requires_valid_novelty_probabilities(layout, invalid, parent_gate):
    output = flat_distribution(torch.zeros(1, 4), layout)
    q_super = torch.tensor([invalid if parent_gate else 0.0])
    q_child = torch.tensor([[0.0, 0.0 if parent_gate else invalid]])

    with pytest.raises(ValueError):
        compose_probabilities(output, q_super, q_child)


def test_composition_preserves_calibrator_precision(layout):
    output = flat_distribution(torch.zeros(1, 4), layout)
    q_super = torch.tensor([0.123456789012], dtype=torch.float64)
    q_child = torch.tensor([[0.123456789012, 0.25]], dtype=torch.float64)

    probabilities = compose_probabilities(output, q_super, q_child)

    assert probabilities.parent_probs.dtype == torch.float64
    assert probabilities.leaf_probs.dtype == torch.float64
    assert probabilities.parent_probs[0, -1].item() == 0.123456789012
    assert probabilities.leaf_probs[0, -1].item() == pytest.approx(0.28713229551492325, abs=1e-12)
