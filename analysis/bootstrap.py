"""Paired image-level bootstrap over saved research scores.

Each labeled split draws one set of resampled evaluation images, stratified into
known and novel images, and every condition in that split is scored on the same
draws. Comparisons across coverage, mask seed, score and scope are therefore
paired. Thresholds stay at their saved known-validation values.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from analysis.data import CHILD_SPLITS, PARENT_SPLITS, condition_key, read_results, score_conditions

BOOTSTRAP_SEED = 4778
RESAMPLES = 2000
COVERAGES = ("0.25", "0.5", "1.0")
SCORES = ("msp", "energy")
SCOPES = ("global", "within-parent")
CHILD_METRICS = ("child_sfr", "child_auroc", "routed_child_accuracy_a", "parent_accuracy_a", "parent_accuracy_b")
PARENT_METRICS = ("parent_sfr", "parent_auroc", "parent_accuracy_a", "parent_accuracy_b")
SUPERCLASS_NAMES = {0: "bird", 1: "dog", 2: "reptile"}


def backbone_label(backbone: str) -> str:
    if backbone.startswith("torchvision:vit_b_16"):
        return "ViT"
    if backbone.startswith("open_clip:ViT-B-16"):
        return "CLIP"
    return backbone


def setup_order(setup: tuple[str, str]) -> tuple[int, int]:
    backbones = {"ViT": 0, "CLIP": 1}
    heads = {"flat": 0, "hierarchical": 1, "clip-zero-shot": 2}
    return backbones.get(backbone_label(setup[0]), 9), heads.get(setup[1], 9)


@dataclass(frozen=True)
class Estimate:
    """A point estimate and its bootstrap replicates on shared resamples."""

    point: float
    replicates: np.ndarray

    def interval(self, level: float = 0.95) -> tuple[float, float]:
        tail = 50 * (1 - level)
        low, high = np.percentile(self.replicates, [tail, 100 - tail])
        return float(low), float(high)

    def __sub__(self, other: "Estimate") -> "Estimate":
        return Estimate(self.point - other.point, self.replicates - other.replicates)


def mean_estimate(estimates: Sequence[Estimate]) -> Estimate:
    if not estimates:
        raise ValueError("Cannot average zero estimates")
    return Estimate(
        float(np.mean([estimate.point for estimate in estimates])),
        np.mean([estimate.replicates for estimate in estimates], axis=0),
    )


def resample_counts(size: int, resamples: int, rng: np.random.Generator) -> np.ndarray:
    """Multiplicity of each image in each resample, equivalent to drawing with replacement."""
    if size < 1:
        raise ValueError("Each bootstrap stratum needs at least one image")
    return rng.multinomial(size, np.full(size, 1 / size), size=resamples).astype(np.float64)


def weighted_rate(counts: np.ndarray, outcomes: np.ndarray) -> np.ndarray:
    return counts @ outcomes.astype(np.float64) / counts.sum(axis=-1)


def weighted_auroc(
    negative_counts: np.ndarray, negative_scores: np.ndarray,
    positive_counts: np.ndarray, positive_scores: np.ndarray,
) -> np.ndarray:
    """AUROC with tied scores counted as one half, for integer image weights.

    With unit weights this equals sklearn's roc_auc_score with positives labeled 1.
    """
    order = np.argsort(negative_scores, kind="stable")
    sorted_scores = negative_scores[order]
    counts = np.atleast_2d(negative_counts)[:, order]
    cumulative = np.concatenate([np.zeros((counts.shape[0], 1)), counts.cumsum(axis=1)], axis=1)
    below = cumulative[:, np.searchsorted(sorted_scores, positive_scores, side="left")]
    through = cumulative[:, np.searchsorted(sorted_scores, positive_scores, side="right")]
    positives = np.atleast_2d(positive_counts)
    wins = (positives * (below + 0.5 * (through - below))).sum(axis=1)
    result = wins / (counts.sum(axis=1) * positives.sum(axis=1))
    return result if np.ndim(negative_counts) > 1 else result[0]


@dataclass
class NovelDetail:
    """Per-image cohort B outcomes for one condition, used for the novel-subclass ranking."""

    true_leaf: np.ndarray
    true_parent: np.ndarray
    accepted: np.ndarray
    routed_leaf: np.ndarray


@dataclass
class SplitEstimates:
    split: str
    cells: dict[tuple, dict[str, Estimate]] = field(default_factory=dict)
    saved: dict[tuple, dict] = field(default_factory=dict)
    novel: dict[tuple, NovelDetail] = field(default_factory=dict)


def _cell(key: tuple) -> tuple:
    """Drop split and split identity from a condition key."""
    return key[2:]


def _ordered(rows: Iterable[dict], index: dict) -> list[dict]:
    ordered = [None] * len(index)
    for row in rows:
        ordered[index[row["image_partition"], row["image_filename"]]] = row
    if any(row is None for row in ordered):
        raise ValueError("A condition is missing evaluation images")
    return ordered


def _check_point(name: str, value: float, saved: dict, key: tuple) -> None:
    if abs(value - float(saved[name])) > 1e-9:
        raise ValueError(f"Bootstrap point {name} for {key} is {value}, saved {saved[name]}")


def _strata(rows: list[dict], novel_cohorts: set[str]) -> tuple[dict, np.ndarray]:
    """Fix the evaluation image order and the novel mask from one condition."""
    ids = sorted((row["image_partition"], row["image_filename"]) for row in rows if row["role"] == "eval")
    index = {image_id: position for position, image_id in enumerate(ids)}
    novel = np.zeros(len(ids), dtype=bool)
    for row in rows:
        if row["role"] == "eval":
            novel[index[row["image_partition"], row["image_filename"]]] = row["cohort"] in novel_cohorts
    return index, novel


def load_child_split(
    directory: Path, saved_rows: dict[tuple, dict], split_index: int,
    *, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED,
) -> SplitEstimates:
    estimates = SplitEstimates(directory.name)
    index = novel = known_counts = novel_counts = None
    for key, rows in score_conditions(directory / "scores.csv.gz"):
        saved = saved_rows[key]
        if index is None:
            index, novel = _strata(rows, {"B"})
            rng = np.random.default_rng([seed, 0, split_index])
            known_counts = resample_counts(int((~novel).sum()), resamples, rng)
            novel_counts = resample_counts(int(novel.sum()), resamples, rng)
        ordered = _ordered((row for row in rows if row["role"] == "eval"), index)
        if any((row["cohort"] == "B") != flag for row, flag in zip(ordered, novel)):
            raise ValueError(f"Cohort membership differs across conditions at {key}")
        score = np.array([float(row["child_score"]) for row in ordered])
        true_parent = np.array([int(row["true_parent_id"]) for row in ordered])
        true_leaf = np.array([int(row["true_leaf_id"]) for row in ordered])
        routed_parent = np.array([int(row["routed_parent_id"]) for row in ordered])
        routed_leaf = np.array([int(row["routed_leaf_id"]) for row in ordered])
        accepted = score <= float(saved["child_threshold"])
        known, unseen = ~novel, novel
        outcomes = {
            "child_sfr": (novel_counts, accepted[unseen]),
            "routed_child_accuracy_a": (known_counts, (true_leaf == routed_leaf)[known]),
            "parent_accuracy_a": (known_counts, (true_parent == routed_parent)[known]),
            "parent_accuracy_b": (novel_counts, (true_parent == routed_parent)[unseen]),
        }
        cell = {}
        for name, (counts, values) in outcomes.items():
            point = float(values.mean())
            _check_point(name, point, saved, key)
            cell[name] = Estimate(point, weighted_rate(counts, values))
        auroc_point = float(weighted_auroc(np.ones(known.sum()), score[known], np.ones(unseen.sum()), score[unseen]))
        _check_point("child_auroc", auroc_point, saved, key)
        cell["child_auroc"] = Estimate(
            auroc_point, weighted_auroc(known_counts, score[known], novel_counts, score[unseen])
        )
        estimates.cells[_cell(key)] = cell
        estimates.saved[_cell(key)] = saved
        estimates.novel[_cell(key)] = NovelDetail(
            true_leaf[unseen], true_parent[unseen], accepted[unseen], routed_leaf[unseen]
        )
    return estimates


def load_parent_split(
    directory: Path, saved_rows: dict[tuple, dict], split_index: int,
    *, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED,
) -> SplitEstimates:
    estimates = SplitEstimates(directory.name)
    index = novel = known_counts = novel_counts = None
    for key, rows in score_conditions(directory / "scores.csv.gz"):
        saved = saved_rows[key]
        if index is None:
            index, novel = _strata(rows, {"C"})
            rng = np.random.default_rng([seed, 1, split_index])
            known_counts = resample_counts(int((~novel).sum()), resamples, rng)
            novel_counts = resample_counts(int(novel.sum()), resamples, rng)
        ordered = _ordered((row for row in rows if row["role"] == "eval"), index)
        score = np.array([float(row["parent_score"]) for row in ordered])
        cohort = np.array([row["cohort"] for row in ordered])
        correct = np.array([row["true_parent_id"] == row["routed_parent_id"] for row in ordered])
        accepted = score <= float(saved["parent_threshold"])
        a_mask, b_mask = cohort[~novel] == "A", cohort[~novel] == "B"
        cell = {}
        cell["parent_sfr"] = Estimate(float(accepted[novel].mean()), weighted_rate(novel_counts, accepted[novel]))
        point = float(weighted_auroc(np.ones((~novel).sum()), score[~novel], np.ones(novel.sum()), score[novel]))
        cell["parent_auroc"] = Estimate(point, weighted_auroc(known_counts, score[~novel], novel_counts, score[novel]))
        for name, mask in (("parent_accuracy_a", a_mask), ("parent_accuracy_b", b_mask)):
            values = correct[~novel][mask]
            counts = known_counts[:, mask]
            cell[name] = Estimate(float(values.mean()), weighted_rate(counts, values))
        for name in PARENT_METRICS:
            _check_point(name, cell[name].point, saved, key)
        estimates.cells[_cell(key)] = cell
        estimates.saved[_cell(key)] = saved
    return estimates


@dataclass
class Summary:
    """Split-level bootstrap estimates with seed and split averaging."""

    child: list[SplitEstimates]
    parent: list[SplitEstimates]
    resamples: int
    seed: int

    def setups(self) -> list[tuple[str, str]]:
        found = {cell[:2] for split in self.child for cell in split.cells}
        return sorted(found, key=setup_order)

    def parent_setups(self) -> list[tuple[str, str]]:
        found = {cell[:2] for split in self.parent for cell in split.cells}
        return sorted(found, key=setup_order)

    def _seed_average(self, split: SplitEstimates, setup, coverage, score, scope, metric) -> Estimate:
        matches = [
            cell[metric] for key, cell in split.cells.items()
            if key[:3] == (*setup, coverage) and key[4:] == (score, scope)
        ]
        return mean_estimate(matches)

    def child_cell(self, setup, coverage: str, score: str, scope: str, metric: str) -> Estimate:
        """Seed-averaged within each split, then averaged across the three splits."""
        return mean_estimate([self._seed_average(split, setup, coverage, score, scope, metric) for split in self.child])

    def child_range(self, setup, coverage: str, score: str, scope: str, metric: str) -> tuple[float, float]:
        points = [self._seed_average(split, setup, coverage, score, scope, metric).point for split in self.child]
        return min(points), max(points)

    def parent_cell(self, setup, held_out: int, metric: str) -> Estimate:
        for split in self.parent:
            for key, cell in split.cells.items():
                if key[:2] == setup and int(split.saved[key]["held_out_parent_id"]) == held_out:
                    return cell[metric]
        raise KeyError((setup, held_out, metric))

    def held_out_parents(self) -> list[int]:
        return sorted({int(saved["held_out_parent_id"]) for split in self.parent for saved in split.saved.values()})

    def acceptance_mismatches(self, left: dict, right: dict) -> tuple[int, int]:
        """Count split/seed pairs whose attained child validation acceptance differs."""
        unequal = total = 0
        for split in self.child:
            for key, saved in split.saved.items():
                if all(key[position] == value for position, value in left.items()):
                    partner = list(key)
                    for position, value in right.items():
                        partner[position] = value
                    partner = tuple(partner)
                    if partner not in split.saved:
                        continue
                    total += 1
                    unequal += saved["child_validation_acceptance"] != split.saved[partner]["child_validation_acceptance"]
        return unequal, total


def build_summary(results: Path, *, resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED) -> Summary:
    child_saved = {condition_key(row): row for row in read_results(results / "research-child" / "results.csv")}
    parent_saved = {condition_key(row): row for row in read_results(results / "research-parent" / "results.csv")}
    child = [
        load_child_split(results / "research-child" / name, child_saved, index, resamples=resamples, seed=seed)
        for index, name in enumerate(CHILD_SPLITS)
    ]
    parent = [
        load_parent_split(results / "research-parent" / name, parent_saved, index, resamples=resamples, seed=seed)
        for index, name in enumerate(PARENT_SPLITS)
    ]
    return Summary(child, parent, resamples, seed)


def novel_subclass_ranking(summary: Summary, setup, score: str, scope: str) -> list[dict]:
    """Full-view SFR per held-out subclass, with its most common routed known subclass."""
    rows = []
    for split in summary.child:
        detail = split.novel[(*setup, "1.0", "", score, scope)]
        for leaf in np.unique(detail.true_leaf):
            mask = detail.true_leaf == leaf
            routed, counts = np.unique(detail.routed_leaf[mask], return_counts=True)
            top = int(np.argmax(counts))
            rows.append({
                "split": split.split,
                "subclass": int(leaf),
                "superclass": int(detail.true_parent[mask][0]),
                "images": int(mask.sum()),
                "sfr": float(detail.accepted[mask].mean()),
                "routed_to": int(routed[top]),
                "routed_share": float(counts[top] / mask.sum()),
            })
    return sorted(rows, key=lambda row: (-row["sfr"], row["subclass"]))


def by_group(pairs: Iterable[tuple[tuple, Estimate]]) -> dict[tuple, list[Estimate]]:
    groups = defaultdict(list)
    for key, estimate in pairs:
        groups[key].append(estimate)
    return groups
