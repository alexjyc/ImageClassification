"""Bootstrap, consistency gate, figures and tables on a synthetic results tree."""

import csv

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from analysis import consistency
from analysis.bootstrap import build_summary, resample_counts, weighted_auroc
from analysis.plots import (
    apply_style, fig_novel_subclass, fig_rq1_coverage, fig_rq2_scope, fig_unseen_superclass, generate,
)
from analysis.tables import main_results
from tests.fixtures.analysis_results import write_results_tree

RESAMPLES = 64


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    return write_results_tree(tmp_path_factory.mktemp("analysis") / "course")


@pytest.fixture(scope="module")
def summary(results):
    return build_summary(results, resamples=RESAMPLES, seed=7)


def test_weighted_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    negatives = rng.integers(0, 10, 40).astype(float)
    positives = rng.integers(3, 13, 30).astype(float)
    expected = roc_auc_score([0] * 40 + [1] * 30, np.concatenate([negatives, positives]))
    assert weighted_auroc(np.ones(40), negatives, np.ones(30), positives) == pytest.approx(expected, abs=1e-12)


def test_weighted_auroc_counts_match_explicit_resample():
    rng = np.random.default_rng(1)
    negatives, positives = rng.normal(size=12), rng.normal(0.5, size=9)
    negative_counts = resample_counts(12, 1, rng)[0]
    positive_counts = resample_counts(9, 1, rng)[0]
    expanded_negatives = np.repeat(negatives, negative_counts.astype(int))
    expanded_positives = np.repeat(positives, positive_counts.astype(int))
    expected = roc_auc_score([0] * 12 + [1] * 9, np.concatenate([expanded_negatives, expanded_positives]))
    assert weighted_auroc(negative_counts, negatives, positive_counts, positives) == pytest.approx(expected)


def test_resample_counts_are_deterministic_and_preserve_size():
    first = resample_counts(25, 10, np.random.default_rng(3))
    second = resample_counts(25, 10, np.random.default_rng(3))
    np.testing.assert_array_equal(first, second)
    assert (first.sum(axis=1) == 25).all()


def test_consistency_gate_passes_and_reports_tampering(results, tmp_path):
    report = consistency.check(results)
    assert report["research-child"]["checked"] == 420 and not report["research-child"]["mismatches"]
    assert report["research-parent"]["checked"] == 15 and not report["research-parent"]["mismatches"]

    tampered = tmp_path / "course"
    for path in results.rglob("*"):
        if path.is_file():
            target = tampered / path.relative_to(results)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    combined = tampered / "research-child" / "results.csv"
    with combined.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    rows[5]["child_sfr"] = str(float(rows[5]["child_sfr"]) + 0.01)
    with combined.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mismatches = consistency.check(tampered)["research-child"]["mismatches"]
    assert len(mismatches) == 1 and "child_sfr" in mismatches[0][1][0]


def test_bootstrap_is_deterministic_and_paired(results, summary):
    setup = summary.setups()[0]
    again = build_summary(results, resamples=RESAMPLES, seed=7)
    other = build_summary(results, resamples=RESAMPLES, seed=8)
    first = summary.child_cell(setup, "0.25", "msp", "global", "child_sfr")
    np.testing.assert_array_equal(first.replicates, again.child_cell(setup, "0.25", "msp", "global", "child_sfr").replicates)
    assert not np.array_equal(first.replicates, other.child_cell(setup, "0.25", "msp", "global", "child_sfr").replicates)
    # Accuracy is shared across scores and scopes, so paired replicates cancel exactly.
    left = summary.child_cell(setup, "1.0", "msp", "global", "routed_child_accuracy_a")
    right = summary.child_cell(setup, "1.0", "energy", "within-parent", "routed_child_accuracy_a")
    assert not (left - right).replicates.any()


def test_point_estimates_match_saved_means(results, summary):
    setup = summary.setups()[2]
    with (results / "research-child" / "results.csv").open(encoding="utf-8", newline="") as stream:
        saved = [row for row in csv.DictReader(stream)
                 if (row["backbone"], row["classifier"], row["coverage"], row["score"], row["scope"])
                 == (*setup, "0.5", "energy", "global")]
    by_split = {}
    for row in saved:
        by_split.setdefault(row["split"], []).append(float(row["child_sfr"]))
    expected = np.mean([np.mean(values) for values in by_split.values()])
    assert summary.child_cell(setup, "0.5", "energy", "global", "child_sfr").point == pytest.approx(expected)


@pytest.mark.parametrize("figure", [fig_rq1_coverage, fig_rq2_scope, fig_unseen_superclass])
def test_figures_save_pdf_and_png(summary, tmp_path, figure):
    apply_style()
    paths = figure(summary, tmp_path)
    assert [path.suffix for path in paths] == [".pdf", ".png"] and all(path.stat().st_size > 0 for path in paths)


def test_novel_subclass_figure_uses_names_when_given(summary, tmp_path):
    apply_style()
    paths = fig_novel_subclass(summary, tmp_path, {40: "hawk"})
    assert all(path.stat().st_size > 0 for path in paths)


def test_main_table_bolds_lowest_sfr(summary):
    table = main_results(summary)
    assert table.count(r"\toprule") == 1 and table.count(r"\textbf") >= 5


def test_generate_writes_every_output(results, tmp_path):
    names = tmp_path / "subclass_mapping.csv"
    names.write_text("index,class\n40,hawk\n87,novel\n", encoding="utf-8")
    outputs = generate(results, tmp_path / "figures", tmp_path / "tables", subclass_names=names, resamples=RESAMPLES)
    for paths in outputs.values():
        assert all(path.exists() for path in paths)
    captions = (tmp_path / "figures" / "captions.md").read_text(encoding="utf-8")
    assert "## Limitations" in captions and "95% CI" in captions
