"""Exercise two archive rerun defects using temporary output directories."""

import csv
from contextlib import contextmanager
from dataclasses import replace
import gzip
from json import JSONDecodeError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.competition_selection import select_competition_setup
from src.config import load_config
from src.data.course import open_course_data
from src.data.splits import build_course_splits
from src.run import run_competition


class ReachedBackbone(Exception):
    """The run accepted upstream evidence and reached backbone loading."""


def stage_selection_inputs(source: Path, destination: Path) -> Path:
    for name in ("research-child", "research-parent"):
        (destination / name).symlink_to(source / name, target_is_directory=True)
    proxy = destination / "competition-dev"
    proxy.mkdir()
    for name in ("resolved_config.yaml", "run_metadata.json", "calibrators.json"):
        (proxy / name).symlink_to(source / "competition-dev" / name)
    return proxy


def stale_selection(root: Path, source: Path) -> None:
    config = load_config(root / "configs/course.yaml", profile="competition")
    with TemporaryDirectory() as directory:
        output = Path(directory)
        proxy = stage_selection_inputs(source, output)
        name = "composed_probabilities.csv.gz"
        (proxy / name).symlink_to(source / "competition-dev" / name)
        config = replace(config, output_root=output, device="cpu")
        assert config.data_root is not None

        @contextmanager
        def corrected_course(data_root: Path):
            with open_course_data(data_root) as original:
                image = next(record for record in original.train if record.filename == "0.jpg")
                parent_map = original.hierarchy.parent_by_subclass
                assert image.subclass_index == 37 and parent_map[37] == parent_map[62]
                train = tuple(replace(record, subclass_index=62) if record is image else record
                              for record in original.train)
                corrected = replace(original, train=train)
                assert original.image_revision(original.train) == corrected.image_revision(corrected.train)
                before = {split.name: split.identity for split in build_course_splits(original, split_seed=config.split_seed)}
                after = {split.name: split.identity for split in build_course_splits(corrected, split_seed=config.split_seed)}
                assert before.keys() == after.keys() and all(before[key] != after[key] for key in before)
                print(f"  Correcting train/0.jpg leaf 37 to 62 changes {len(before)} split hashes; JPEG revision matches")
                yield corrected

        with patch("src.run.open_course_data", corrected_course), patch(
            "src.run.load_supervised_vit", side_effect=ReachedBackbone
        ), patch("src.run.load_clip", side_effect=ReachedBackbone):
            try:
                run_competition(config)
            except ReachedBackbone:
                print("REPRODUCED stale selection: archive CLI accepts evidence and reaches backbone load")
            else:
                raise AssertionError("Expected fixture to reach the backbone sentinel")


def unsupported_candidate(source: Path) -> None:
    with TemporaryDirectory() as directory:
        output = Path(directory)
        proxy = stage_selection_inputs(source, output)
        name = "composed_probabilities.csv.gz"
        fields = ("backbone", "classifier", "score", "scope", "fold")
        unavailable = ("parent_ids", "parent_probabilities", "marginal_parent_id",
                       "leaf_ids", "leaf_probabilities", "marginal_leaf_id")
        with gzip.open(source / "competition-dev" / name, "rt", newline="") as old, gzip.open(
            proxy / name, "wt", newline="", compresslevel=1
        ) as new:
            reader = csv.DictReader(old)
            writer = csv.DictWriter(new, fieldnames=reader.fieldnames)
            writer.writeheader()
            first = next(reader)
            key = tuple(first[field] for field in fields)
            first.update(dict.fromkeys(unavailable, ""))
            writer.writerow(first)
            changed = 1
            for row in reader:
                if tuple(row[field] for field in fields) == key:
                    row.update(dict.fromkeys(unavailable, ""))
                    changed += 1
                writer.writerow(row)
        print(f"  Simulated missing probability support in {changed} rows from one candidate and one fold")
        try:
            select_competition_setup(output)
        except JSONDecodeError as error:
            print(f"REPRODUCED unsupported proxy candidate aborts selection: {type(error).__name__}: {error}")
        else:
            raise AssertionError("Expected fixture to reproduce the selection failure")


if __name__ == "__main__":
    root = Path.cwd()
    evidence = root / "results/course"
    stale_selection(root, evidence)
    unsupported_candidate(evidence)
