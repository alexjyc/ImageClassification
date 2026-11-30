"""Rank final competition setups using archived labeled validation results."""

import csv
import gzip
import json
from collections import Counter, defaultdict
from collections.abc import Collection
from hashlib import file_digest
from math import isclose, isfinite, log
from pathlib import Path
from statistics import mean

import yaml

from src.data.course import NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID


_SETUP_FIELDS = ("backbone", "classifier", "score", "scope")
_DECODERS = ("parent-first", "marginal-argmax")
_CRITERION = (
    "Minimize the equally weighted mean of pooled held-out superclass and subclass "
    "categorical cross-entropy on labeled proxy images. Resolve ties by lower mean "
    "full-view research child SFR, lower mean full-view research parent SFR, then setup identifiers."
)


def _research_results(path: Path, split_ids: dict, level: str) -> dict:
    fields = _SETUP_FIELDS if level == "child" else _SETUP_FIELDS[:2]
    groups = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if float(row["coverage"]) != 1.0:
                continue
            split = row["split"]
            group = groups[tuple(row[field] for field in fields)]
            if split in group or row["mask_seed"] or row["split_identity"] != split_ids.get(split):
                raise ValueError(f"Inconsistent full-view research row in {path}")
            sfr, auroc = (float(row[f"{level}_{metric}"]) for metric in ("sfr", "auroc"))
            if not (0 <= sfr <= 1 and 0 <= auroc <= 1):
                raise ValueError(f"Invalid research metrics in {path}")
            group[split] = {
                "split": split,
                "sfr": sfr,
                "auroc": auroc,
                **{field: int(row[field]) for field in ("support_a", "support_b", "support_c")},
            }
    results = {}
    for key, group in groups.items():
        if group.keys() != split_ids.keys():
            raise ValueError(f"Incomplete research results for {key} in {path}")
        splits = [group[split] for split in sorted(group)]
        results[key] = {
            "mean_sfr": mean(row["sfr"] for row in splits),
            "mean_auroc": mean(row["auroc"] for row in splits),
            "splits": splits,
        }
    return results


def _proxy_groups(path: Path, split_ids: dict, image_count: int) -> dict:
    groups = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            group = groups[tuple(row[field] for field in _SETUP_FIELDS)]
            image = row["image_partition"], row["image_filename"]
            split = f"competition-dev-{row['fold']}"
            if (
                image[0] != "train" or image in group or row["cohort"] not in ("A", "B", "C")
                or row["split_identity"] != split_ids.get(split)
            ):
                raise ValueError(f"Inconsistent held-out proxy row for {image} in {path}")
            group[image] = row

    truth_fields = ("fold", "cohort", "true_parent_id", "true_leaf_id")
    expected = None
    for group in groups.values():
        truth = {image: tuple(row[field] for field in truth_fields) for image, row in group.items()}
        if expected is None:
            expected = truth
        if len(group) != image_count or truth != expected:
            raise ValueError(f"Proxy candidates must share the same held-out images and labels in {path}")
    return groups


def _proxy_level(
    rows: Collection[dict[str, str]], level: str, novel_id: int, novel_cohorts: tuple[str, ...]
) -> tuple[float, dict]:
    losses = []
    support = Counter()
    correct = Counter()
    for row in rows:
        original = int(row[f"true_{level}_id"])
        unseen = row["cohort"] in novel_cohorts
        target = novel_id if unseen else original
        category = "unseen" if unseen else "seen"
        ids = json.loads(row[f"{level}_ids"])
        probabilities = json.loads(row[f"{level}_probabilities"])
        if (
            len(ids) != len(probabilities) or ids != sorted(set(ids)) or target not in ids
            or ids[-1] != novel_id or (original in ids) == unseen
            or not all(isfinite(value) and value >= 0 for value in probabilities)
            or not isclose(sum(probabilities), 1.0, rel_tol=0.0, abs_tol=1e-6)
        ):
            raise ValueError(f"Invalid {level} probabilities for proxy image {row['image_filename']}")
        probability = probabilities[ids.index(target)]
        if probability <= 0:
            raise ValueError(f"Zero {level} target probability for proxy image {row['image_filename']}")
        losses.append(-log(probability))
        hard = int(row[f"hard_{level}_id"])
        marginal = ids[probabilities.index(max(probabilities))]
        if hard not in ids or marginal != int(row[f"marginal_{level}_id"]):
            raise ValueError(f"Invalid {level} prediction for proxy image {row['image_filename']}")
        for group in ("overall", category):
            support[group] += 1
            correct["parent-first", group] += hard == target
            correct["marginal-argmax", group] += marginal == target
    if not support["seen"] or not support["unseen"]:
        raise ValueError(f"Proxy evaluation needs both seen and unseen {level} targets")
    return mean(losses), {
        decoder: {
            group: {"correct": correct[decoder, group], "support": n, "accuracy": correct[decoder, group] / n}
            for group, n in support.items()
        }
        for decoder in _DECODERS
    }


def select_competition_setup(output_root: Path) -> dict:
    """Select a single setup and return the evidence and hashes for its ranking."""
    tables = {
        "research-child": output_root / "research-child/results.csv",
        "research-parent": output_root / "research-parent/results.csv",
        "competition-dev": output_root / "competition-dev/composed_probabilities.csv.gz",
    }
    inputs = {"sha256": {}, "split_identities": {}}
    split_ids = inputs["split_identities"]
    metadata_by_profile = {}
    for profile, table in tables.items():
        metadata_path = table.with_name("run_metadata.json")
        config_path = table.with_name("resolved_config.yaml")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        metadata_by_profile[profile] = metadata
        split_ids[profile] = metadata["split_identities"]
        if (
            metadata["profile"] != profile or config["profile"] != profile
            or split_ids[profile].keys() != {f"{profile}-{fold}" for fold in range(3)}
        ):
            raise ValueError(f"Expected the full three-split {profile} output in {table.parent}")
        expected = {
            "dataset_revision": metadata["dataset_revision"],
            "split_seed": config["split_seed"],
            "head_seed": metadata["head_seed"],
        }
        if expected["head_seed"] != config["head_seed"] or any(
            inputs.setdefault(field, value) != value for field, value in expected.items()
        ):
            raise ValueError("Selection inputs must share the labeled dataset revision and split and head seeds")
        for path in (table, metadata_path, config_path):
            with path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            inputs["sha256"][path.relative_to(output_root).as_posix()] = digest
    proxy = _proxy_groups(
        tables["competition-dev"], split_ids["competition-dev"], metadata_by_profile["competition-dev"]["proxy_image_count"]
    )
    child = _research_results(tables["research-child"], split_ids["research-child"], "child")
    parent = _research_results(tables["research-parent"], split_ids["research-parent"], "parent")
    if len(proxy) != 20 or proxy.keys() != child.keys() or {key[:2] for key in proxy} != parent.keys():
        raise ValueError("Selection needs matching proxy and research results for all 20 candidates")

    candidates = []
    for key, group in proxy.items():
        rows = group.values()
        parent_loss, parent_accuracy = _proxy_level(rows, "parent", NOVEL_SUPERCLASS_ID, ("C",))
        leaf_loss, leaf_accuracy = _proxy_level(rows, "leaf", NOVEL_SUBCLASS_ID, ("B", "C"))
        candidates.append({
            **dict(zip(_SETUP_FIELDS, key, strict=True)),
            "mean_cross_entropy": mean((parent_loss, leaf_loss)),
            "parent_cross_entropy": parent_loss,
            "leaf_cross_entropy": leaf_loss,
            "research_child": child[key],
            "research_parent": parent[key[:2]],
            "proxy": {
                "cohort_counts": dict(Counter(row["cohort"] for row in rows)),
                "accuracy": {
                    decoder: {"parent": parent_accuracy[decoder], "leaf": leaf_accuracy[decoder]}
                    for decoder in _DECODERS
                },
            },
        })
    candidates.sort(key=lambda row: (
        row["mean_cross_entropy"], row["research_child"]["mean_sfr"], row["research_parent"]["mean_sfr"],
        *(row[field] for field in _SETUP_FIELDS),
    ))
    return {"selected": candidates[0], "criterion": _CRITERION, "candidates": candidates, "inputs": inputs}
