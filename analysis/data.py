"""Read saved research results and per-image score rows."""

from collections.abc import Iterator
import csv
import gzip
from itertools import groupby
from pathlib import Path

from src.subclass_report import CONDITION_FIELDS

CHILD_SPLITS = tuple(f"research-child-{index}" for index in range(3))
PARENT_SPLITS = tuple(f"research-parent-{index}" for index in range(3))


def condition_key(row: dict) -> tuple:
    return tuple(row[field] for field in CONDITION_FIELDS)


def read_results(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def score_conditions(path: Path) -> Iterator[tuple[tuple, list[dict]]]:
    """Yield each condition's score rows in file order."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for key, rows in groupby(csv.DictReader(stream), key=condition_key):
            yield key, list(rows)
