import csv
import gzip
import json
import math
import subprocess
import sys
from collections import Counter

import pytest
import torch
import yaml

from src import calibrate
from src.data.course import LabelIndex
from src.heads import ClassLayout, flat_distribution
from src.scores import route_parent, score_children

from test_research_smoke import REPO_ROOT, SmallCLIP, SmallViT, read_rows
from test_subclass_grid import _write_three_holdouts_release


@pytest.fixture
def layout():
    return ClassLayout(
        LabelIndex.from_ids({0, 2}),
        LabelIndex.from_ids({4, 16, 33, 56}),
        (0, 1, 0, 1),
        ((0, 2), (1, 3)),
    )


def test_competition_dev_command_has_help():
    process = subprocess.run(
        [sys.executable, "-m", "src.run", "competition-dev", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert "competition-dev" in process.stdout


def test_logistic_calibration_returns_novelty_probabilities_for_each_score():
    scores = torch.tensor([-2.0, -1.0, 1.0, 2.0])
    targets = torch.tensor([0, 0, 1, 1])
    fitted = calibrate.fit_logistic_calibrator(scores, targets)
    assert fitted is not None

    probabilities = fitted.predict(torch.tensor([[-100.0, -2.0, 0.0], [2.0, 100.0, 0.0]]))
    assert probabilities.shape == (2, 3)
    assert torch.isfinite(probabilities).all()
    assert ((0 <= probabilities) & (probabilities <= 1)).all()
    assert probabilities[0, 0] < probabilities[0, 1] < probabilities[0, 2]
    assert probabilities[0, 2] < probabilities[1, 0] < probabilities[1, 1]
    assert probabilities[:, 2].tolist() == pytest.approx([0.5, 0.5])
    torch.testing.assert_close(
        fitted.predict(torch.tensor([-2.0, 2.0])),
        torch.stack((probabilities[0, 1], probabilities[1, 0])),
    )


@pytest.mark.parametrize("targets", [[], [0, 0], [1, 1]])
def test_logistic_calibration_requires_both_outcomes(targets):
    scores = torch.arange(len(targets), dtype=torch.float)
    assert calibrate.fit_logistic_calibrator(scores, torch.tensor(targets)) is None


@pytest.mark.parametrize("full_hierarchy", [False, True])
def test_composition_keeps_numeric_columns_at_probability_boundaries(layout, full_hierarchy):
    if full_hierarchy:
        layout = ClassLayout(
            LabelIndex.from_ids(set(range(3))),
            LabelIndex.from_ids(set(range(87))),
            (0,) * 29 + (1,) * 29 + (2,) * 29,
            (tuple(range(29)), tuple(range(29, 58)), tuple(range(58, 87))),
        )
        parent_ids, leaf_ids = tuple(range(4)), tuple(range(88))
        parent, leaf = [1 / 3] * 3, [1 / 87] * 87
        logits = torch.zeros(3, 87)
    else:
        parent_ids, leaf_ids = (0, 2, 3), (4, 16, 33, 56, 87)
        parent, leaf = [0.6, 0.4], [0.3, 0.3, 0.3, 0.1]
        logits = torch.tensor([[3.0, 3.0, 3.0, 1.0]]).log().repeat(3, 1)

    probabilities = calibrate.compose_probabilities(
        flat_distribution(logits, layout),
        torch.tensor([0.0, 1.0, 0.0]),
        torch.tensor([[0.0], [0.5], [1.0]]).expand(-1, len(parent)),
    )

    assert probabilities.parent_ids == parent_ids
    assert probabilities.leaf_ids == leaf_ids
    torch.testing.assert_close(probabilities.parent_probs, torch.tensor([
        [*parent, 0.0], [0.0] * len(parent) + [1.0], [*parent, 0.0],
    ]))
    torch.testing.assert_close(probabilities.leaf_probs, torch.tensor([
        [*leaf, 0.0], [0.0] * len(leaf) + [1.0], [0.0] * len(leaf) + [1.0],
    ]))


@pytest.mark.parametrize(
    ("scope", "child_raw_scores"),
    [("global", [7 / 11, 7 / 11]), ("within-parent", [0.5, 0.2])],
)
def test_calibrated_probabilities_apply_one_child_calibrator_to_each_branch(
    layout, scope, child_raw_scores
):
    output = flat_distribution(torch.tensor([[3.0, 4.0, 3.0, 1.0]]).log(), layout)
    targets = torch.tensor([0, 0, 1, 1])
    parent = calibrate.fit_logistic_calibrator(torch.tensor([0.1, 0.2, 0.4, 0.5]), targets)
    child = calibrate.fit_logistic_calibrator(torch.tensor([0.1, 0.2, 0.5, 0.7]), targets)

    probabilities = calibrate.calibrated_probabilities(
        output, parent, child, classifier_kind="flat", score="msp", scope=scope
    )

    q_parent = parent.predict(torch.tensor([5 / 11])).item()
    q_first, q_second = child.predict(torch.tensor(child_raw_scores)).tolist()
    first, second = (1 - q_parent) * 6 / 11, (1 - q_parent) * 5 / 11
    assert probabilities is not None
    torch.testing.assert_close(probabilities.parent_probs, probabilities.parent_probs.new_tensor([
        [first, second, q_parent],
    ]))
    torch.testing.assert_close(probabilities.leaf_probs, probabilities.leaf_probs.new_tensor([[
        first * (1 - q_first) / 2,
        second * (1 - q_second) * 0.8,
        first * (1 - q_first) / 2,
        second * (1 - q_second) * 0.2,
        q_parent + first * q_first + second * q_second,
    ]]))
    for distribution in (probabilities.parent_probs, probabilities.leaf_probs):
        assert torch.isfinite(distribution).all()
        assert (distribution >= 0).all()
        torch.testing.assert_close(distribution.sum(dim=1), distribution.new_ones(1))
    assert probabilities.leaf_probs[0, -1] >= probabilities.parent_probs[0, -1]


@pytest.mark.parametrize(("has_parent", "has_child"), [(False, True), (True, False)])
def test_composed_probabilities_are_unavailable_when_either_calibrator_is_missing(
    layout, has_parent, has_child
):
    fitted = calibrate.fit_logistic_calibrator(torch.tensor([0.0, 1.0]), torch.tensor([0, 1]))
    output = flat_distribution(torch.zeros(1, 4), layout)

    assert calibrate.calibrated_probabilities(
        output, fitted if has_parent else None, fitted if has_child else None,
        classifier_kind="flat", score="msp", scope="global",
    ) is None


def test_marginal_leaf_argmax_can_choose_a_different_parent_than_the_hard_decoder(layout):
    output = flat_distribution(torch.tensor([[3.0, 4.0, 3.0, 1.0]]).log(), layout)
    probabilities = calibrate.compose_probabilities(output, torch.zeros(1), torch.zeros(1, 2))
    routing = route_parent(output)
    child_score = score_children(output, classifier_kind="flat", score="msp").global_score
    hard = calibrate.decode_predictions(
        layout, routing, child_score,
        parent_threshold=calibrate.fit_threshold(torch.tensor([1.0])),
        child_threshold=calibrate.fit_threshold(torch.tensor([1.0])),
    )

    parent_ids, leaf_ids = calibrate.marginal_argmax(probabilities)

    assert parent_ids.tolist() == hard.parent_ids.tolist() == [0]
    assert leaf_ids.tolist() == [16]
    assert hard.leaf_ids.tolist() == [4]


def test_proxy_report_measures_child_support_by_true_parent_and_holds_out_whole_folds(tmp_path):
    from src.proxy_calibration import write_proxy_calibration

    cases = [
        (0, "A", 1, 6, 0.10, -0.40),
        (0, "B", 2, 12, 0.25, 0.80),
        (0, "C", 0, 0, 0.80, None),
        (1, "A", 0, 1, 0.15, -0.30),
        (1, "A", 2, 13, 0.30, -0.20),
        (1, "C", 1, 7, 0.85, None),
        (2, "A", 0, 2, 0.20, -0.10),
        (2, "A", 1, 8, 0.35, 0.00),
        (2, "C", 2, 14, 0.90, None),
    ]
    rows = [
        {
            "fold": fold, "cohort": cohort, "true_parent_id": parent, "true_leaf_id": leaf,
            "parent_score": parent_score, "child_score": child_score, "routed_parent_id": (parent + 1) % 3,
            "image_partition": "train", "image_filename": f"{leaf}.jpg",
            "backbone": "vit", "classifier": "flat", "score": "energy", "scope": scope,
        }
        for fold, cohort, parent, leaf, parent_score, child_score in cases
        for scope in ("global", "within-parent")
    ]

    write_proxy_calibration(tmp_path, rows, (0, 1, 2))

    support = {
        (row["fold"], int(row["true_parent_id"])): (int(row["seen_child"]), int(row["novel_child"]))
        for row in read_rows(tmp_path / "child_support.csv")
    }
    assert support == {
        ("0", 0): (0, 0), ("0", 1): (1, 0), ("0", 2): (0, 1),
        ("1", 0): (1, 0), ("1", 1): (0, 0), ("1", 2): (1, 0),
        ("2", 0): (1, 0), ("2", 1): (1, 0), ("2", 2): (0, 0),
        ("pooled", 0): (2, 0), ("pooled", 1): (2, 0), ("pooled", 2): (1, 1),
    }

    predictions = read_rows(tmp_path / "probabilities.csv")
    parents = [row for row in predictions if row["gate"] == "parent"]
    children = [row for row in predictions if row["gate"] == "child"]
    assert len(parents) == 9
    assert len(children) == 12
    assert {(row["cohort"], row["is_novel"]) for row in parents} == {
        ("A", "0"), ("B", "0"), ("C", "1"),
    }
    assert {(row["cohort"], row["is_novel"]) for row in children} == {("A", "0"), ("B", "1")}
    assert all(row["held_out_probability"] == "" for row in children if row["fold"] == "0")
    assert all(
        0 < float(row["held_out_probability"]) < 1 for row in children if row["fold"] != "0"
    )
    assert all(0 < float(row["pooled_probability"]) < 1 for row in children)

    reliability = {
        (row["gate"], row["scope"], row["fold"]): row
        for row in read_rows(tmp_path / "reliability.csv")
    }
    held_out = reliability["child", "within-parent", "0"]
    assert (held_out["fit_positive"], held_out["fit_negative"]) == ("0", "4")
    assert (held_out["eval_positive"], held_out["eval_negative"]) == ("1", "1")
    assert (float(held_out["fit_score_min"]), float(held_out["fit_score_max"])) == (-0.30, 0.0)
    assert (held_out["brier"], held_out["log_loss"], held_out["auroc"]) == ("", "", "")
    single_class_eval = reliability["child", "within-parent", "1"]
    fold_one = sorted(
        (row for row in children if row["scope"] == "within-parent" and row["fold"] == "1"),
        key=lambda row: float(row["raw_score"]),
    )
    without_fold_one = calibrate.fit_logistic_calibrator(
        torch.tensor([-0.40, 0.80, -0.10, 0.00], dtype=torch.float64),
        torch.tensor([0, 1, 0, 0]),
    )
    expected = without_fold_one.predict(torch.tensor([-0.30, -0.20], dtype=torch.float64)).tolist()
    assert [float(row["held_out_probability"]) for row in fold_one] == pytest.approx(expected)
    assert float(single_class_eval["brier"]) == pytest.approx(sum(q**2 for q in expected) / 2)
    assert float(single_class_eval["log_loss"]) == pytest.approx(-sum(math.log1p(-q) for q in expected) / 2)
    assert single_class_eval["auroc"] == ""

    saved = json.loads((tmp_path / "calibrators.json").read_text(encoding="utf-8"))
    assert saved["logistic_settings"]["penalty"] == "l2"
    assert saved["transfer"]["proxy_known_parent_count"] == 2
    assert saved["transfer"]["final_known_parent_count"] == 3
    assert len(saved["parent"]) == 1
    assert {entry["scope"] for entry in saved["child"]} == {"global", "within-parent"}
    for entry in saved["child"]:
        fitted = entry["calibrator"]
        assert (fitted["positive_support"], fitted["negative_support"]) == (1, 5)
        assert (fitted["score_min"], fitted["score_max"]) == (-0.40, 0.80)


def test_competition_dev_scores_the_training_folds_and_exports_composed_vectors(tmp_path, monkeypatch):
    import open_clip
    from torchvision import models

    from src import run

    prompt_leaves = []

    def tokenize(prompts):
        leaves = tuple(int(prompt.rsplit("-", 1)[1]) for prompt in prompts)
        prompt_leaves.append(leaves)
        return torch.tensor(leaves)

    monkeypatch.setattr(models, "vit_b_16", lambda **kwargs: SmallViT())
    monkeypatch.setattr(open_clip, "create_model", lambda *args, **kwargs: SmallCLIP())
    monkeypatch.setattr(open_clip, "get_tokenizer", lambda name: tokenize)
    _write_three_holdouts_release(tmp_path / "release")
    config = yaml.safe_load((REPO_ROOT / "configs/course.yaml").read_text(encoding="utf-8"))
    config.update(device="cpu", data_root="release", output_root="output", feature_batch_size=32)
    config_path = tmp_path / "course.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert run.main(["competition-dev", "--config", str(config_path)]) == 0
    finally:
        torch.set_num_threads(threads)

    output = tmp_path / "output" / "competition-dev"
    manifests = {}
    for path in (output / "manifests").glob("*.json"):
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifests[str(manifest["split_index"])] = manifest
    assert set(manifests) == {"0", "1", "2"}
    assert Counter(prompt_leaves) == Counter(
        tuple(manifest["known_subclass_ids"]) for manifest in manifests.values()
    )
    evaluation = {}
    for fold, manifest in manifests.items():
        assert set(manifest["known_superclass_ids"]) == {0, 1, 2} - {int(fold)}
        for row in manifest["rows"]:
            assert row["image_id"][0] == "train"
            if row["role"] == "eval":
                evaluation[fold, *row["image_id"]] = row
            else:
                assert row["subclass_index"] in manifest["known_subclass_ids"]
    assert len(evaluation) == len({key[1:] for key in evaluation}) == 36

    def image_key(row):
        return row["fold"], row["image_partition"], row["image_filename"]

    def score_key(row):
        return *image_key(row), row["backbone"], row["classifier"], row["score"], row["scope"]

    raw = read_rows(output / "proxy_scores.csv")
    assert Counter(image_key(row) for row in raw) == Counter({key: 20 for key in evaluation})
    raw_by_key = {score_key(row): row for row in raw}
    assert len(raw_by_key) == len(raw)
    for row in raw:
        truth = evaluation[image_key(row)]
        assert (row["cohort"], int(row["true_parent_id"]), int(row["true_leaf_id"])) == (
            truth["cohort"], truth["superclass_index"], truth["subclass_index"],
        )
        assert 0 <= float(row["parent_score"]) <= 0.5 + 1e-6
        if truth["cohort"] == "C":
            assert row["child_score"] == ""
        else:
            assert math.isfinite(float(row["child_score"]))

    gates = {
        (row["gate"], *score_key(row)): row
        for row in read_rows(output / "probabilities.csv")
    }
    with gzip.open(output / "composed_probabilities.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        composed = list(csv.DictReader(stream))
    assert Counter(score_key(row) for row in composed) == Counter(raw_by_key.keys())
    for row in composed:
        fold, _, _, backbone, classifier, _, _ = score_key(row)
        manifest = manifests[fold]
        parent_ids, leaf_ids = json.loads(row["parent_ids"]), json.loads(row["leaf_ids"])
        assert parent_ids == [*manifest["known_superclass_ids"], 3]
        assert leaf_ids == [*manifest["known_subclass_ids"], 87]
        parent, leaf = json.loads(row["parent_probabilities"]), json.loads(row["leaf_probabilities"])
        assert len(parent) == len(parent_ids) and len(leaf) == len(leaf_ids)
        for distribution in (parent, leaf):
            assert all(math.isfinite(value) and 0 <= value <= 1 for value in distribution)
            assert sum(distribution) == pytest.approx(1)
        assert leaf[-1] >= parent[-1]
        parent_gate = gates["parent", *image_key(row), backbone, classifier, "msp", "global"]
        assert parent[-1] == pytest.approx(float(parent_gate["held_out_probability"]))
        if raw_by_key[score_key(row)]["cohort"] != "C":
            child_gate = gates["child", *score_key(row)]
            true_parent = int(child_gate["true_parent_id"])
            branch_mass = sum(prob for leaf_id, prob in zip(leaf_ids, leaf) if leaf_id // 6 == true_parent)
            novelty = float(child_gate["held_out_probability"])
            assert branch_mass == pytest.approx(parent[parent_ids.index(true_parent)] * (1 - novelty))
        assert int(row["marginal_parent_id"]) == parent_ids[parent.index(max(parent))]
        assert int(row["marginal_leaf_id"]) == leaf_ids[leaf.index(max(leaf))]
        hard_parent, hard_leaf = int(row["hard_parent_id"]), int(row["hard_leaf_id"])
        assert hard_parent in parent_ids and hard_leaf in leaf_ids
        assert hard_leaf == 87 or hard_leaf // 6 == hard_parent
