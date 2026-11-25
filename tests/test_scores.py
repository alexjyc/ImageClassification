from dataclasses import replace

import pytest
import torch

from src.data.course import LabelIndex
from src.heads import ClassLayout, flat_distribution


@pytest.fixture
def layout():
    return ClassLayout(
        superclasses=LabelIndex.from_ids({0, 2}),
        subclasses=LabelIndex.from_ids({4, 16, 33, 56}),
        parent_by_child=(0, 1, 0, 1),
        children_by_parent=((0, 2), (1, 3)),
    )


def test_parent_route_is_shared_across_child_scopes_and_differs_from_global_top_leaf(layout):
    from src.scores import route_parent, score_children

    output = flat_distribution(torch.tensor([[3., 4., 3., 1.], [1., 2., 2., 4.]]).log(), layout)
    routing = route_parent(output)
    assert routing.parent_index.tolist() == [0, 1]
    assert routing.child_index.tolist() == [0, 3]
    assert output.leaf_probs.argmax(dim=1).tolist() == [1, 3]
    torch.testing.assert_close(routing.parent_score, torch.tensor([5 / 11, 3 / 9]))

    scores = score_children(output, classifier_kind="flat", score="msp")
    torch.testing.assert_close(scores.select("global", routing.parent_index), torch.tensor([7 / 11, 5 / 9]))
    torch.testing.assert_close(scores.select("within-parent", routing.parent_index), torch.tensor([.5, 2 / 6]))
    torch.testing.assert_close(scores.within_parent, torch.tensor([[.5, .2], [1 / 3, 2 / 6]]))


def test_msp_is_zero_within_a_one_child_branch():
    from src.scores import route_parent, score_children

    layout = ClassLayout(
        superclasses=LabelIndex.from_ids({0, 2}),
        subclasses=LabelIndex.from_ids({5, 8, 13}),
        parent_by_child=(0, 1, 0),
        children_by_parent=((0, 2), (1,)),
    )
    output = flat_distribution(torch.tensor([[1., 9., 1.]]).log(), layout)
    routing = route_parent(output)
    assert routing.parent_index.tolist() == [1]
    scores = score_children(output, classifier_kind="flat", score="msp")
    assert scores.select("within-parent", routing.parent_index).item() == 0
    assert scores.global_score.item() > 0


@pytest.mark.parametrize("classifier_kind", ["flat", "clip-zero-shot"])
def test_flat_and_clip_energy_use_one_logit_vector_for_all_scopes(layout, classifier_kind):
    from src.scores import prepare_energy_logits, score_children

    logits = torch.tensor([[3., 7., 4., -2.], [-1000., -998., -999., -997.]])
    output = flat_distribution(logits, layout)
    expected = logits - logits.mean(dim=1, keepdim=True) if classifier_kind == "flat" else logits
    torch.testing.assert_close(prepare_energy_logits(output, classifier_kind), expected)
    scores = score_children(output, classifier_kind=classifier_kind, score="energy")
    torch.testing.assert_close(scores.global_score, -torch.logsumexp(expected, dim=1))
    torch.testing.assert_close(scores.within_parent, torch.stack([
        -torch.logsumexp(expected[:, (0, 2)], dim=1),
        -torch.logsumexp(expected[:, (1, 3)], dim=1),
    ], dim=1))


@pytest.mark.parametrize("classifier_kind", ["flat", "clip-zero-shot"])
def test_energy_keeps_checkpoint_origin_only_for_clip(layout, classifier_kind):
    from src.scores import score_children

    logits = torch.tensor([[2., 5., 1., -3.], [3., 7., -6., 2.]], dtype=torch.float64)
    offset = torch.tensor([[13.], [-17.]], dtype=logits.dtype)
    first = score_children(flat_distribution(logits, layout), classifier_kind=classifier_kind, score="energy")
    shifted = score_children(flat_distribution(logits + offset, layout), classifier_kind=classifier_kind, score="energy")
    change = offset if classifier_kind == "clip-zero-shot" else torch.zeros_like(offset)
    torch.testing.assert_close(shifted.global_score, first.global_score - change[:, 0])
    torch.testing.assert_close(shifted.within_parent, first.within_parent - change)


def test_hierarchical_energy_preserves_parent_term_and_centers_each_logit_block(layout):
    from src.scores import prepare_energy_logits, score_children

    child = torch.tensor([[2., 9., 4., 3.], [7., 11., -1., 2.]], dtype=torch.float64)
    parent = torch.tensor([[9., 1.], [-3., 3.]], dtype=torch.float64)
    output = replace(flat_distribution(child, layout), parent_logits=parent)
    expected = torch.tensor([[3., -1., 5., -7.], [1., 7.5, -7., -1.5]], dtype=child.dtype)
    torch.testing.assert_close(prepare_energy_logits(output, "hierarchical"), expected)

    shifted = replace(
        output,
        parent_logits=parent + torch.tensor([[8.], [-12.]]),
        leaf_logits=child + torch.tensor([[15., -13., 15., -13.], [9., 3., 9., 3.]]),
    )
    torch.testing.assert_close(prepare_energy_logits(shifted, "hierarchical"), expected)
    scores = score_children(output, classifier_kind="hierarchical", score="energy")
    torch.testing.assert_close(scores.global_score, -torch.logsumexp(expected, dim=1))
    torch.testing.assert_close(scores.within_parent[:, 0], -torch.logsumexp(expected[:, (0, 2)], dim=1))
    torch.testing.assert_close(scores.within_parent[:, 1], -torch.logsumexp(expected[:, (1, 3)], dim=1))
