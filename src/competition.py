"""Validate and write internal predictions for the competition test archive."""

from collections.abc import Sequence
import csv
import gzip
import json
from pathlib import Path

import torch

from src.calibrate import HardPredictions, LogisticCalibrator, OpenSetProbabilities
from src.data.course import CourseHierarchy, NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID


def validate_image_ids(actual: Sequence[str], expected: Sequence[str]) -> None:
    """Require one prediction per expected ID in the declared order."""
    actual_set, expected_set = set(actual), set(expected)
    if len(actual_set) != len(actual) or len(expected_set) != len(expected):
        raise ValueError("Duplicate image IDs in predictions or expected inventory")
    if actual_set != expected_set:
        raise ValueError(
            f"Image IDs do not match the expected inventory: {len(expected_set - actual_set)} missing, "
            f"{len(actual_set - expected_set)} extra"
        )
    if tuple(actual) != tuple(expected):
        raise ValueError("Image IDs are not in the expected order")


def load_pooled_calibrators(
    path: Path, choice: dict,
) -> tuple[LogisticCalibrator | None, LogisticCalibrator | None]:
    """Load the selected setup's pooled models using the recorded calibration keys."""
    report = json.loads(path.read_text(encoding="utf-8"))
    selected = []
    for level, keys in (
        ("parent", ("backbone", "classifier")),
        ("child", ("backbone", "classifier", "score", "scope")),
    ):
        matches = [row for row in report[level] if all(row[key] == choice[key] for key in keys)]
        if len(matches) != 1:
            raise ValueError(f"Expected one pooled {level} calibrator entry for the selected setup")
        settings = matches[0]["calibrator"]
        selected.append(LogisticCalibrator(**settings) if settings is not None else None)
    return selected[0], selected[1]


def example_inventory(path: Path, archive_ids: Sequence[str]) -> dict:
    """Compare IDs with the released example, whose labels are illustrative."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        example_ids = [row["image"] for row in reader]
    example, archive = set(example_ids), set(archive_ids)
    return {
        "example_columns": columns,
        "example_image_count": len(example_ids),
        "example_extra_ids": len(example - archive),
        "example_missing_ids": len(archive - example),
        "example_archive_order_matches": tuple(image for image in example_ids if image in archive) == tuple(archive_ids),
    }


def _hard_rows(hierarchy: CourseHierarchy, predictions: HardPredictions, count: int) -> list[tuple[int, int]]:
    parent_ids, leaf_ids = predictions.parent_ids, predictions.leaf_ids
    if parent_ids is None or leaf_ids is None or parent_ids.shape != (count,) or leaf_ids.shape != (count,):
        raise ValueError("Expected one hard superclass and subclass label per image")
    rows = list(zip(parent_ids.tolist(), leaf_ids.tolist(), strict=True))
    parents = set(hierarchy.known_superclass_ids) | {NOVEL_SUPERCLASS_ID}
    for parent, leaf in rows:
        if type(parent) is not int or type(leaf) is not int or parent not in parents:
            raise ValueError("Invalid hard superclass or subclass label")
        if leaf != NOVEL_SUBCLASS_ID and hierarchy.parent_by_subclass.get(leaf) != parent:
            raise ValueError("Hard superclass and subclass labels must follow the course hierarchy")
    return rows


def _validate_probabilities(probabilities: OpenSetProbabilities, count: int) -> None:
    for matrix, ids, width in (
        (probabilities.parent_probs, probabilities.parent_ids, NOVEL_SUPERCLASS_ID + 1),
        (probabilities.leaf_probs, probabilities.leaf_ids, NOVEL_SUBCLASS_ID + 1),
    ):
        if tuple(ids) != tuple(range(width)):
            raise ValueError("Probability columns must follow the full numeric class order")
        if matrix.shape != (count, width):
            raise ValueError(f"Expected a ({count}, {width}) probability matrix")
        if not (matrix.isfinite() & (matrix >= 0)).all():
            raise ValueError("Probabilities must be finite and nonnegative")
        sums = matrix.sum(dim=1)
        if not torch.allclose(sums, torch.ones_like(sums), atol=1e-6, rtol=0):
            raise ValueError("Each probability vector must sum to one")
    if not (probabilities.leaf_probs[:, -1] >= probabilities.parent_probs[:, -1]).all():
        raise ValueError("Novel subclass probability must include the novel superclass probability")


def write_competition_outputs(
    output: Path,
    image_ids: Sequence[str],
    expected_ids: Sequence[str],
    hierarchy: CourseHierarchy,
    hard: HardPredictions,
    probabilities: OpenSetProbabilities | None,
) -> None:
    """Write archive-aligned hard labels and any supported probability vectors."""
    validate_image_ids(image_ids, expected_ids)
    hard_rows = _hard_rows(hierarchy, hard, len(image_ids))
    if probabilities is not None:
        _validate_probabilities(probabilities, len(image_ids))

    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("image", "superclass_index", "subclass_index"))
        writer.writerows((image, *labels) for image, labels in zip(image_ids, hard_rows, strict=True))

    path = output / "probabilities.csv.gz"
    if probabilities is None:
        path.unlink(missing_ok=True)
        return
    with gzip.open(path, "wt", encoding="utf-8", newline="", compresslevel=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(("image", "superclass_probabilities", "subclass_probabilities"))
        writer.writerows(
            (image, json.dumps(parent), json.dumps(leaf))
            for image, parent, leaf in zip(
                image_ids, probabilities.parent_probs.tolist(), probabilities.leaf_probs.tolist(), strict=True,
            )
        )
