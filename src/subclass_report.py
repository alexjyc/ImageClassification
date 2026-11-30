"""Verify the saved subclass research grid and report paired SFR and AUROC."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
import csv
import gzip
from hashlib import sha256
from itertools import groupby, product
import json
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import median

from sklearn.metrics import roc_auc_score

from src.data.course import NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID


CONDITION_FIELDS = (
    "split", "split_identity", "backbone", "classifier", "coverage", "mask_seed", "score", "scope",
)
PARTIAL_COVERAGES = ("0.25", "0.5")
FULL_COVERAGE = ("1.0", "")
SCORES = ("msp", "energy")
SCOPES = ("global", "within-parent")
SPLITS = tuple(f"research-child-{index}" for index in range(3))


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _key(row: dict) -> tuple:
    return tuple(row[field] for field in CONDITION_FIELDS)


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _manifest(directory: Path, index: int, identity: str) -> tuple[dict, dict]:
    name = SPLITS[index]
    path = directory / "manifests" / f"{name}-{identity}.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    fingerprint = manifest.pop("identity")
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    _require(fingerprint == identity == sha256(payload.encode("utf-8")).hexdigest(),
             f"Manifest identity mismatch for {name}")
    _require((manifest["profile"], manifest["split_index"]) == ("research-child", index),
             f"Wrong manifest for {name}")
    known_parents = set(manifest["known_superclass_ids"])
    known_leaves = set(manifest["known_subclass_ids"])
    _require(known_parents == {0, 1, 2}, f"{name} must retain all three superclasses")
    images = set()
    truth = {}
    parent_by_leaf = {}
    for row in manifest["rows"]:
        image_id = tuple(row["image_id"])
        role, cohort = row["role"], row["cohort"]
        parent, leaf = row["superclass_index"], row["subclass_index"]
        _require(image_id not in images, f"Duplicate manifest image {image_id} in {name}")
        images.add(image_id)
        _require(parent in known_parents and parent_by_leaf.setdefault(leaf, parent) == parent,
                 f"Invalid manifest hierarchy for {image_id} in {name}")
        if role == "eval":
            _require(cohort == ("A" if leaf in known_leaves else "B"),
                     f"Invalid evaluation cohort for {image_id} in {name}")
        else:
            _require(role in ("fit", "known_val") and leaf in known_leaves and cohort is None,
                     f"Invalid fit or validation image {image_id} in {name}")
        if role != "fit":
            truth[image_id] = (role, cohort or "", parent, leaf)
    held_out = Counter(parent for leaf, parent in parent_by_leaf.items() if leaf not in known_leaves)
    _require(held_out == {parent: 2 for parent in known_parents},
             f"{name} must hold out two subclasses per superclass")
    return truth, {leaf: parent_by_leaf[leaf] for leaf in known_leaves}


def _threshold(scores: list[float]) -> tuple[float, float]:
    support = len(scores)
    cutoff = sorted(scores)[ceil(0.95 * support) - 1]
    return cutoff, sum(score <= cutoff for score in scores) / support


def recompute_condition(rows: Iterable[dict], truth: dict, parent_by_leaf: dict) -> tuple[dict, dict]:
    """Reconstruct gates, decisions and aggregate metrics from one condition's score rows."""
    routes = {}
    validation = []
    evaluation = []
    for row in rows:
        image_id = row["image_partition"], row["image_filename"]
        role, cohort = row["role"], row["cohort"]
        parent, leaf = int(row["true_parent_id"]), int(row["true_leaf_id"])
        _require(truth.get(image_id) == (role, cohort, parent, leaf) and image_id not in routes,
                 f"Unexpected membership, truth or duplicate score row for {image_id}")
        parent_score, child_score = float(row["parent_score"]), float(row["child_score"])
        _require(isfinite(parent_score) and isfinite(child_score), f"Nonfinite score for {image_id}")
        routed_parent, routed_leaf = int(row["routed_parent_id"]), int(row["routed_leaf_id"])
        _require(parent_by_leaf.get(routed_leaf) == routed_parent, f"Invalid route for {image_id}")
        routes[image_id] = (parent_score, routed_parent, routed_leaf)
        predictions = row["predicted_parent_id"], row["predicted_leaf_id"]
        if role == "known_val":
            _require(predictions == ("", ""), f"Unexpected validation predictions for {image_id}")
            validation.append((parent_score, child_score))
        else:
            evaluation.append((image_id, cohort, parent, leaf, parent_score, child_score,
                               routed_parent, routed_leaf, predictions))
    _require(routes.keys() == truth.keys(), "Score rows omit manifest images")
    _require(bool(validation), "Known validation is empty")
    parent_threshold, parent_rate = _threshold([parent for parent, _ in validation])
    child_threshold, child_rate = _threshold([child for _, child in validation])
    cohorts = []
    child_scores = []
    counts = Counter()
    for (image_id, cohort, parent, leaf, parent_score, child_score,
         routed_parent, routed_leaf, predictions) in evaluation:
        accept_parent, accept_child = parent_score <= parent_threshold, child_score <= child_threshold
        predicted_parent = routed_parent if accept_parent else NOVEL_SUPERCLASS_ID
        predicted_leaf = routed_leaf if accept_parent and accept_child else NOVEL_SUBCLASS_ID
        _require(predictions == (str(predicted_parent), str(predicted_leaf)),
                 f"Saved predictions disagree with the validation gates for {image_id}")
        cohorts.append(cohort == "B")
        child_scores.append(child_score)
        counts[cohort] += 1
        counts["child_accept_b"] += cohort == "B" and accept_child
        counts["joint_accept_a"] += cohort == "A" and accept_parent and accept_child
        counts[f"parent_correct_{cohort}"] += parent == routed_parent
        counts["child_correct_a"] += cohort == "A" and leaf == routed_leaf
        counts["novel_parent"] += predicted_parent == NOVEL_SUPERCLASS_ID
        counts["novel_leaf"] += predicted_leaf == NOVEL_SUBCLASS_ID
    a, b = counts["A"], counts["B"]
    _require(bool(a and b), "Subclass evaluation needs both A and B")
    return {
        "parent_threshold": parent_threshold,
        "child_threshold": child_threshold,
        "parent_validation_support": len(validation),
        "child_validation_support": len(validation),
        "support_a": a,
        "support_b": b,
        "support_c": 0,
        "child_sfr": counts["child_accept_b"] / b,
        "child_auroc": float(roc_auc_score(cohorts, child_scores)),
        "parent_sfr": None,
        "parent_auroc": None,
        "parent_accuracy_a": counts["parent_correct_A"] / a,
        "parent_accuracy_b": counts["parent_correct_B"] / b,
        "routed_child_accuracy_a": counts["child_correct_a"] / a,
        "parent_validation_acceptance": parent_rate,
        "child_validation_acceptance": child_rate,
        "joint_known_acceptance": counts["joint_accept_a"] / a,
        "predicted_novel_parent": counts["novel_parent"],
        "predicted_novel_leaf": counts["novel_leaf"],
    }, routes


def _check_summary(row: dict, metrics: dict) -> None:
    key = _key(row)
    _require(row.keys() - set(CONDITION_FIELDS) == metrics.keys(), f"Unexpected summary fields for {key}")
    for name, expected in metrics.items():
        actual = row[name]
        if isinstance(expected, float):
            agrees = bool(actual) and isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-12)
        else:
            agrees = actual == ("" if expected is None else str(expected))
        _require(agrees, f"Summary {name} for {key} is {actual!r}, expected {expected!r}")


def _verify_split(directory: Path, summary: dict, truth: dict, parent_by_leaf: dict) -> None:
    seen = set()
    routed = {}
    with gzip.open(directory / "scores.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        for key, rows in groupby(csv.DictReader(stream), key=_key):
            _require(key in summary and key not in seen, f"Unexpected or repeated score condition {key}")
            seen.add(key)
            try:
                metrics, routes = recompute_condition(rows, truth, parent_by_leaf)
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from error
            _check_summary(summary[key], metrics)
            _require(routed.setdefault(key[:-2], routes) == routes,
                     f"Parent scores or raw routing differ across score/scope for {key}")
    _require(seen == summary.keys(), f"Missing score conditions for {directory.name}")


def _verify_grid(root: Path) -> list[dict]:
    metadata = json.loads((root / "run_metadata.json").read_text(encoding="utf-8"))
    seeds = metadata["mask_seeds"]
    _require(len(seeds) == 3 and len(set(seeds)) == 3 and all(type(seed) is int for seed in seeds),
             "The primary grid requires three distinct integer mask seeds")
    conditions = [*product(PARTIAL_COVERAGES, map(str, seeds)), FULL_COVERAGE]
    declared = [(str(row["coverage"]), "" if row["mask_seed"] is None else str(row["mask_seed"]))
                for row in metadata["conditions"]]
    _require(Counter(declared) == Counter(conditions), "Metadata coverage/seed grid is incomplete")
    identities = metadata["split_identities"]
    _require(identities.keys() == set(SPLITS), "Metadata must contain all three research-child splits")

    rows = _rows(root / "results.csv")
    summary = {_key(row): row for row in rows}
    _require(len(rows) == len(summary) == 420, "Expected 420 distinct combined result rows")
    backbones = defaultdict(set)
    for row in rows:
        backbones[row["backbone"]].add(row["classifier"])
    default_heads = {"flat", "hierarchical"}
    _require(len(backbones) == 2 and all(
        heads == (default_heads | {"clip-zero-shot"} if name.startswith("open_clip:") else default_heads)
        for name, heads in backbones.items()
    ) and sum(map(len, backbones.values())) == 5, "Expected the five classifier setups")
    setups = [(name, head) for name, heads in backbones.items() for head in heads]
    seen_held_out_leaves = set()
    for index, name in enumerate(SPLITS):
        identity = identities[name]
        directory = root / name
        expected = {
            (name, identity, backbone, classifier, coverage, seed, score, scope)
            for (backbone, classifier), (coverage, seed), (score, scope) in product(
                setups, conditions, product(SCORES, SCOPES)
            )
        }
        split_rows = _rows(directory / "results.csv")
        split_summary = {_key(row): row for row in split_rows}
        _require(len(split_rows) == 140 and split_summary.keys() == expected,
                 f"Unexpected result grid for {name}")
        _require(all(summary.get(key) == row for key, row in split_summary.items()),
                 f"Combined results disagree with {name}")
        truth, parent_by_leaf = _manifest(directory, index, identity)
        held_out_leaves = {leaf for _, cohort, _, leaf in truth.values() if cohort == "B"}
        _require(seen_held_out_leaves.isdisjoint(held_out_leaves), f"Repeated held-out class in {name}")
        seen_held_out_leaves.update(held_out_leaves)
        _verify_split(directory, split_summary, truth, parent_by_leaf)
    return rows


def paired_rows(rows: Sequence[dict]) -> tuple[list[dict], list[dict]]:
    """Pair each partial condition with full view and each global score with its within-parent score."""
    indexed = {_key(row): row for row in rows}
    rq1, rq2 = [], []
    for key, row in sorted(indexed.items()):
        split, identity, backbone, classifier, coverage, seed, score, scope = key
        if coverage != FULL_COVERAGE[0]:
            full_key = (split, identity, backbone, classifier, *FULL_COVERAGE, score, scope)
            rq1.append(_pair(row, indexed[full_key], "partial", "full"))
        if scope == "global":
            within = indexed[(*key[:-1], "within-parent")]
            rq2.append(_pair(row, within, "global", "within"))
    return rq1, rq2


def _pair(left: dict, right: dict, left_label: str, right_label: str) -> dict:
    comparison = {field: left[field] for field in CONDITION_FIELDS}
    if left_label == "global":
        del comparison["scope"]
    for field in ("child_sfr", "child_validation_acceptance", "child_auroc"):
        first, second = float(left[field]), float(right[field])
        comparison[f"{left_label}_{field}"] = first
        comparison[f"{right_label}_{field}"] = second
        comparison[f"delta_{field}"] = second - first
    comparison["equal_child_validation_acceptance"] = comparison["delta_child_validation_acceptance"] == 0
    return comparison


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _variation(values: list[float], scale: int) -> str:
    return f"{median(values) * scale:+.3f} [{min(values) * scale:+.3f}, {max(values) * scale:+.3f}]"


def _directions(rows: list[dict], field: str) -> str:
    values = [row[field] for row in rows]
    tolerance = 1e-12 if field == "delta_child_auroc" else 0
    lower = sum(value < -tolerance for value in values)
    higher = sum(value > tolerance for value in values)
    return f"{lower} / {len(values) - lower - higher} / {higher}"


def _write_analysis(root: Path, rows: list[dict], rq1: list[dict], rq2: list[dict]) -> None:
    lines = [
        "# Course subclass experiments", "",
        f"Recomputed all {len(rows)} result rows from the saved per-image scores. Each condition "
        "uses its split manifest's labeled evaluation and known-validation images. Thresholds "
        "use the 95% known-validation order statistic with ties accepted. Shared image IDs and "
        "seeds select the same masks across setups through the deterministic mask function. "
        "Child SFR measures acceptance of cohort B before superclass rejection. Child AUROC "
        "ranks B against A using the raw child novelty scores.", "",
        "| Holdout | A | B | C | Known validation |", "| --- | ---: | ---: | ---: | ---: |",
    ]
    for split in SPLITS:
        row = next(row for row in rows if row["split"] == split)
        counts = [row[field] for field in ("support_a", "support_b", "support_c", "child_validation_support")]
        lines.append(f"| {split} | {' | '.join(counts)} |")
    lines += ["", "| Coverage | Attained child validation acceptance |",
              "| --- | ---: |"]
    for coverage in (*PARTIAL_COVERAGES, FULL_COVERAGE[0]):
        rates = [float(row["child_validation_acceptance"]) for row in rows if row["coverage"] == coverage]
        lines.append(f"| {float(coverage):.0%} | {min(rates):.2%} to {max(rates):.2%} |")

    rq1_groups = defaultdict(list)
    for row in rq1:
        rq1_groups[tuple(row[field] for field in ("backbone", "classifier", "score", "scope"))].append(row)
    lines += [
        "", "## RQ1. Does greater coverage increase silent failure?", "",
        "Each partial-coverage condition is paired with the same full-view reference for its "
        "holdout, setup, score and scope. The full-view result is shared across seeds. "
        "Deltas are full minus partial, in percentage points. Ranges span seeds and holdouts. "
        "The rise column counts holdouts where full SFR exceeds 25% SFR at all seeds. "
        "Monotonic requires a strict rise from 25% through 50% to full view at every seed.", "",
        "| Backbone | Classifier | Score | Scope | Rise | Monotonic | "
        "25% to full median [range] | 50% to full median [range] | Unequal acceptance pairs |",
        "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    rise_count = equal_rise_count = 0
    for group, pairs in sorted(rq1_groups.items()):
        rates = {(row["split"], row["coverage"], row["mask_seed"]): row for row in pairs}
        rises = monotonic = 0
        for split in SPLITS:
            at_25 = [row for row in pairs if row["split"] == split and row["coverage"] == "0.25"]
            rise = all(row["delta_child_sfr"] > 0 for row in at_25)
            rises += rise
            equal_rise_count += rise and all(row["equal_child_validation_acceptance"] for row in at_25)
            at_50 = [rates[(split, "0.5", row["mask_seed"])] for row in at_25]
            monotonic += all(
                low["partial_child_sfr"] < mid["partial_child_sfr"] < mid["full_child_sfr"]
                for low, mid in zip(at_25, at_50, strict=True)
            )
        rise_count += rises
        variation = [_variation([row["delta_child_sfr"] for row in pairs if row["coverage"] == coverage], 100)
                     for coverage in PARTIAL_COVERAGES]
        unequal = sum(not row["equal_child_validation_acceptance"] for row in pairs)
        lines.append(f"| {' | '.join(group)} | {rises}/3 | {monotonic}/3 | {' | '.join(variation)} | {unequal} |")
    lines += [
        "", f"Full-view SFR rose above 25% SFR at every seed for {rise_count} of "
        f"{len(rq1_groups) * len(SPLITS)} holdout/setup/score/scope groups. Of those, {equal_rise_count} "
        "had equal attained acceptance in all full-versus-25% comparisons. Treat differences "
        "at unequal attained rates as comparisons across operating points. Occlusion changes "
        "the input distribution as well as how much of the image is visible.", "",
        "AUROC changes use the same shared full-view reference and are in AUROC units.", "",
        "| Partial coverage | Full-minus-partial AUROC median [range] | Lower / same / higher full-view AUROC |",
        "| --- | ---: | ---: |",
    ]
    for coverage in PARTIAL_COVERAGES:
        pairs = [row for row in rq1 if row["coverage"] == coverage]
        variation = _variation([row["delta_child_auroc"] for row in pairs], 1)
        lines.append(f"| {float(coverage):.0%} | {variation} | {_directions(pairs, 'delta_child_auroc')} |")
    lines += [
        "",
        "[Per-seed coverage comparisons](rq1_pairs.csv)", "",
        "## RQ2. Does within-parent scoring reduce silent failure?", "",
        "Within-parent and global scores are paired on the same split, backbone, classifier, "
        "score, coverage and seed using the same raw superclass route. Lower SFR favors "
        "within-parent scoring when attained acceptance is equal. Unequal acceptance "
        "pairs compare different operating points. Positive AUROC deltas favor within-parent "
        "scoring on the ranking measure across thresholds.", "",
        "| Backbone | Classifier | Score | Lower / same / higher SFR at equal acceptance | "
        "Lower / same / higher SFR at unequal acceptance | AUROC delta median [range] |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    rq2_groups = defaultdict(list)
    for row in rq2:
        rq2_groups[tuple(row[field] for field in ("backbone", "classifier", "score"))].append(row)
    for group, pairs in sorted(rq2_groups.items()):
        equal = [row for row in pairs if row["equal_child_validation_acceptance"]]
        unequal = [row for row in pairs if not row["equal_child_validation_acceptance"]]
        lines.append(f"| {' | '.join(group)} | {_directions(equal, 'delta_child_sfr')} | "
                     f"{_directions(unequal, 'delta_child_sfr')} | "
                     f"{_variation([row['delta_child_auroc'] for row in pairs], 1)} |")
    equal = [row for row in rq2 if row["equal_child_validation_acceptance"]]
    lines += [
        "", f"Across {len(equal)} matched conditions with equal attained acceptance, the counts "
        f"for lower, equal and higher within-parent SFR were {_directions(equal, 'delta_child_sfr')}. "
        f"There were {len(rq2) - len(equal)} matched conditions with unequal attained acceptance. "
        f"Across all {len(rq2)} conditions, the counts for lower, equal and higher within-parent "
        f"AUROC were {_directions(rq2, 'delta_child_auroc')}.", "",
        "[Matched scope comparisons](rq2_pairs.csv)", "",
    ]
    (root / "analysis.md").write_text("\n".join(lines), encoding="utf-8")


def verify_and_report(root: Path) -> Path:
    rows = _verify_grid(root)
    rq1, rq2 = paired_rows(rows)
    _write_csv(root / "rq1_pairs.csv", rq1)
    _write_csv(root / "rq2_pairs.csv", rq2)
    _write_analysis(root, rows, rq1, rq2)
    return root / "analysis.md"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Research-child all-splits output directory")
    args = parser.parse_args(argv)
    print(verify_and_report(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
