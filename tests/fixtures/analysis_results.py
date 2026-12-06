"""A small synthetic results/course tree shaped like the saved research outputs.

Summary rows are produced by the same recomputation the consistency gate uses, so
a correct analysis layer must reproduce them exactly.
"""

import csv
import gzip
from hashlib import sha256
from math import ceil
from pathlib import Path
import random

from analysis.consistency import _truth, recompute_parent
from src.subclass_report import CONDITION_FIELDS, recompute_condition

BACKBONES = ("torchvision:vit_b_16:IMAGENET1K_V1", "open_clip:ViT-B-16:openai:quick-gelu")
SETUPS = [(BACKBONES[0], "flat"), (BACKBONES[0], "hierarchical"), (BACKBONES[1], "flat"),
          (BACKBONES[1], "hierarchical"), (BACKBONES[1], "clip-zero-shot")]
COVERAGE_SEEDS = [("0.25", "11"), ("0.25", "22"), ("0.25", "33"), ("0.5", "11"), ("0.5", "22"), ("0.5", "33"),
                  ("1.0", "")]
KNOWN_LEAVES = {0: [10, 11], 1: [20, 21], 2: [30, 31]}
CHILD_SCORE_FIELDS = (*CONDITION_FIELDS, "role", "image_partition", "image_filename", "cohort", "true_parent_id",
                      "true_leaf_id", "parent_score", "child_score", "routed_parent_id", "routed_leaf_id",
                      "predicted_parent_id", "predicted_leaf_id")
PARENT_SCORE_FIELDS = (*CONDITION_FIELDS, "role", "image_partition", "image_filename", "cohort", "true_parent_id",
                       "true_leaf_id", "parent_score", "routed_parent_id", "predicted_parent_id")


def _rng(*parts) -> random.Random:
    return random.Random(int.from_bytes(sha256(repr(parts).encode()).digest()[:8], "big"))


def _cutoff(scores: list[float]) -> float:
    return sorted(scores)[ceil(0.95 * len(scores)) - 1]


def _child_images(split: int) -> list[tuple]:
    images = []
    for parent, leaves in KNOWN_LEAVES.items():
        for number in range(8):
            images.append(("known_val", "", parent, leaves[number % 2], f"v{parent}{number}.jpg"))
        for number in range(5):
            images.append(("eval", "A", parent, leaves[number % 2], f"a{parent}{number}.jpg"))
        for number in range(4):
            images.append(("eval", "B", parent, 40 + 3 * split + parent, f"b{parent}{number}.jpg"))
    return images


def _write(path: Path, fields, rows: list[dict], compress: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open(path, "wt", encoding="utf-8", newline="") if compress else path.open(
        "w", encoding="utf-8", newline="")
    with opener as stream:
        writer = csv.DictWriter(stream, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _child_split(root: Path, split: int) -> list[dict]:
    name = f"research-child-{split}"
    images = _child_images(split)
    score_rows, summaries = [], []
    for setup in SETUPS:
        for coverage, seed in COVERAGE_SEEDS:
            route = _rng(name, setup, coverage, seed)
            routes = []
            for role, cohort, parent, leaf, filename in images:
                routed_parent = parent if route.random() < 0.85 else (parent + 1) % 3
                routed_leaf = leaf if cohort != "B" and routed_parent == parent and route.random() < 0.8 else (
                    KNOWN_LEAVES[routed_parent][route.randrange(2)])
                routes.append((route.random() * (1.0 if cohort != "B" else 1.4), routed_parent, routed_leaf))
            for score in ("msp", "energy"):
                for scope in ("global", "within-parent"):
                    draw = _rng(name, setup, coverage, seed, score, scope)
                    child = [round(draw.random() + (0.35 if image[1] == "B" else 0.0), 4) for image in images]
                    parent_scores = [round(value, 4) for value, _, _ in routes]
                    known = [index for index, image in enumerate(images) if image[0] == "known_val"]
                    parent_cut = _cutoff([parent_scores[index] for index in known])
                    child_cut = _cutoff([child[index] for index in known])
                    condition = dict(zip(CONDITION_FIELDS, (
                        name, f"identity-{name}", *setup, coverage, seed, score, scope)))
                    rows = []
                    for index, (role, cohort, parent, leaf, filename) in enumerate(images):
                        _, routed_parent, routed_leaf = routes[index]
                        predicted = ("", "")
                        if role == "eval":
                            accept_parent = parent_scores[index] <= parent_cut
                            predicted = (routed_parent if accept_parent else 3,
                                         routed_leaf if accept_parent and child[index] <= child_cut else 87)
                        rows.append({
                            **condition, "role": role, "image_partition": "train", "image_filename": filename,
                            "cohort": cohort, "true_parent_id": parent, "true_leaf_id": leaf,
                            "parent_score": parent_scores[index], "child_score": child[index],
                            "routed_parent_id": routed_parent, "routed_leaf_id": routed_leaf,
                            "predicted_parent_id": predicted[0], "predicted_leaf_id": predicted[1],
                        })
                    text_rows = [{key: str(value) for key, value in row.items()} for row in rows]
                    metrics, _ = recompute_condition(text_rows, *_truth(text_rows))
                    summaries.append({**condition, **{
                        key: "" if value is None else value for key, value in metrics.items()}})
                    score_rows.extend(rows)
    _write(root / "research-child" / name / "scores.csv.gz", CHILD_SCORE_FIELDS, score_rows, compress=True)
    _write(root / "research-child" / name / "results.csv", summaries[0].keys(), summaries)
    return summaries


def _parent_split(root: Path, split: int) -> list[dict]:
    name = f"research-parent-{split}"
    retained = [parent for parent in KNOWN_LEAVES if parent != split]
    images = []
    for parent in retained:
        for number in range(8):
            images.append(("known_val", "", parent, KNOWN_LEAVES[parent][number % 2], f"v{parent}{number}.jpg"))
        for number in range(5):
            images.append(("eval", "A", parent, KNOWN_LEAVES[parent][number % 2], f"a{parent}{number}.jpg"))
        for number in range(3):
            images.append(("eval", "B", parent, 50 + parent, f"b{parent}{number}.jpg"))
    for number in range(8):
        images.append(("eval", "C", split, KNOWN_LEAVES[split][number % 2], f"c{number}.jpg"))
    score_rows, summaries = [], []
    for setup in SETUPS:
        draw = _rng(name, setup)
        condition = dict(zip(CONDITION_FIELDS, (name, f"identity-{name}", *setup, "1.0", "", "msp", "global")))
        scores = [round(draw.random() * (1.5 if image[1] == "C" else 1.0), 4) for image in images]
        cut = _cutoff([score for score, image in zip(scores, images) if image[0] == "known_val"])
        rows = []
        for score, (role, cohort, parent, leaf, filename) in zip(scores, images):
            routed = parent if parent in retained and draw.random() < 0.9 else retained[draw.randrange(2)]
            rows.append({
                **condition, "role": role, "image_partition": "train", "image_filename": filename,
                "cohort": cohort, "true_parent_id": parent, "true_leaf_id": leaf, "parent_score": score,
                "routed_parent_id": routed,
                "predicted_parent_id": "" if role == "known_val" else (routed if score <= cut else 3),
            })
        text_rows = [{key: str(value) for key, value in row.items()} for row in rows]
        summaries.append({**condition, **recompute_parent(text_rows), "held_out_parent_id": split})
        score_rows.extend(rows)
    _write(root / "research-parent" / name / "scores.csv.gz", PARENT_SCORE_FIELDS, score_rows, compress=True)
    _write(root / "research-parent" / name / "results.csv", summaries[0].keys(), summaries)
    return summaries


def write_results_tree(root: Path) -> Path:
    """Write research-child and research-parent outputs with combined summaries."""
    for profile, writer in (("research-child", _child_split), ("research-parent", _parent_split)):
        rows = [row for split in range(3) for row in writer(root, split)]
        _write(root / profile / "results.csv", rows[0].keys(), rows)
    return root
