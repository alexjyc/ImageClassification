"""Recompute saved research metrics from per-image score rows.

Thresholds are refit from the known-validation rows stored with each condition,
so this check needs neither manifests nor cached features.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from sklearn.metrics import roc_auc_score
import torch

from analysis.data import CHILD_SPLITS, PARENT_SPLITS, condition_key, read_results, score_conditions
from src.calibrate import fit_threshold
from src.data.course import NOVEL_SUPERCLASS_ID
from src.subclass_report import recompute_condition

TOLERANCE = 1e-6


def _truth(rows: list[dict]) -> tuple[dict, dict]:
    """Derive expected membership and the known leaf-to-parent map from the rows themselves."""
    truth, parent_by_leaf = {}, {}
    for row in rows:
        parent, leaf = int(row["true_parent_id"]), int(row["true_leaf_id"])
        truth[row["image_partition"], row["image_filename"]] = (row["role"], row["cohort"], parent, leaf)
        if row["cohort"] != "B":
            parent_by_leaf[leaf] = parent
    return truth, parent_by_leaf


def recompute_parent(rows: list[dict]) -> dict:
    """Parent gate metrics for one whole-superclass rotation condition."""
    validation = torch.tensor([float(row["parent_score"]) for row in rows if row["role"] == "known_val"],
                              dtype=torch.float64)
    threshold = fit_threshold(validation)
    evaluation = [row for row in rows if row["role"] == "eval"]
    scores = [float(row["parent_score"]) for row in evaluation]
    cohorts = [row["cohort"] for row in evaluation]
    accepted = [score <= threshold.value for score in scores]
    by_cohort = {cohort: [row for row in evaluation if row["cohort"] == cohort] for cohort in "ABC"}

    def accuracy(cohort):
        group = by_cohort[cohort]
        return sum(row["true_parent_id"] == row["routed_parent_id"] for row in group) / len(group)

    support_c = len(by_cohort["C"])
    return {
        "parent_threshold": threshold.value,
        "parent_validation_acceptance": threshold.validation_acceptance,
        "parent_validation_support": threshold.support,
        "support_a": len(by_cohort["A"]),
        "support_b": len(by_cohort["B"]),
        "support_c": support_c,
        "parent_sfr": sum(ok for ok, cohort in zip(accepted, cohorts) if cohort == "C") / support_c,
        "parent_auroc": float(roc_auc_score([cohort == "C" for cohort in cohorts], scores)),
        "parent_accuracy_a": accuracy("A"),
        "parent_accuracy_b": accuracy("B"),
        "predicted_novel_parent": sum(row["predicted_parent_id"] == str(NOVEL_SUPERCLASS_ID) for row in evaluation),
    }


def _compare(saved: dict, recomputed: dict) -> list[str]:
    problems = []
    for name, expected in recomputed.items():
        actual = saved.get(name, "")
        if expected is None:
            if actual != "":
                problems.append(f"{name}: saved {actual!r}, recomputed unavailable")
        elif isinstance(expected, float):
            if actual == "" or abs(float(actual) - expected) > TOLERANCE:
                problems.append(f"{name}: saved {actual!r}, recomputed {expected!r}")
        elif str(expected) != actual:
            problems.append(f"{name}: saved {actual!r}, recomputed {expected!r}")
    return problems


def check(results: Path) -> dict:
    """Return per-profile counts of checked rows and any mismatches."""
    report = {}
    for profile, splits in (("research-child", CHILD_SPLITS), ("research-parent", PARENT_SPLITS)):
        combined = {condition_key(row): row for row in read_results(results / profile / "results.csv")}
        checked, mismatches, missing = 0, [], set(combined)
        for split in splits:
            for key, rows in score_conditions(results / profile / split / "scores.csv.gz"):
                if key not in combined:
                    mismatches.append((key, ["condition absent from results.csv"]))
                    continue
                missing.discard(key)
                if profile == "research-child":
                    metrics, _ = recompute_condition(rows, *_truth(rows))
                else:
                    metrics = recompute_parent(rows)
                problems = _compare(combined[key], metrics)
                if problems:
                    mismatches.append((key, problems))
                checked += 1
        mismatches.extend((key, ["no score rows"]) for key in sorted(missing))
        report[profile] = {"rows": len(combined), "checked": checked, "mismatches": mismatches}
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/course"))
    args = parser.parse_args(argv)
    report = check(args.results)
    failed = False
    for profile, summary in report.items():
        bad = summary["mismatches"]
        print(f"{profile}: {summary['checked']}/{summary['rows']} conditions recomputed, {len(bad)} mismatched")
        for key, problems in bad[:20]:
            failed = True
            print(f"  {key}")
            for problem in problems:
                print(f"    {problem}")
        failed |= bool(bad)
    print("Consistency gate", "FAILED" if failed else "PASSED", f"(abs tolerance {TOLERANCE})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
