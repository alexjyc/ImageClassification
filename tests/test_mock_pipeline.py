import csv
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
from pathlib import Path

import pytest
import yaml

from tests.fixtures.mock_course import (
    LEAF_IDS,
    LEAF_PROBS,
    PARENT_IDS,
    PARENT_PROBS,
    write_audit_release,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def write_config(tmp_path, profile, **overrides):
    config = yaml.safe_load((REPO_ROOT / "configs" / f"{profile}.yaml").read_text())
    output = tmp_path / "results"
    config.update(output_root=str(output), **overrides)
    path = tmp_path / f"{profile}.yaml"
    path.write_text(yaml.safe_dump(config))
    return path, output


def run_cli(command, config):
    proc = subprocess.run(
        [sys.executable, "-m", "src.run", command, "--config", str(config)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    return proc.stdout


@pytest.fixture(scope="module")
def mock_output(tmp_path_factory):
    config, output = write_config(tmp_path_factory.mktemp("mock"), "mock")
    run_cli("mock", config)
    return output


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_audit_cli_reads_config_and_prints_release_inventory(tmp_path):
    release = tmp_path / "release"
    write_audit_release(release)
    config, _ = write_config(tmp_path, "course", data_root="release")

    assert json.loads(run_cli("audit-data", config)) == {
        "train_images": 2,
        "test_images": 2,
        "known_superclasses": 2,
        "known_subclasses": 2,
        "subclasses_per_superclass": {"0": 1, "2": 1},
        "example_columns": ["image", "superclass_index", "subclass_index"],
        "example_extra_ids": 1,
        "example_missing_ids": 1,
    }


def test_mock_cli_persists_the_complete_paired_grid(mock_output):
    with (mock_output / "results.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 56
    assert {row["backbone"] for row in rows} == {"mock-rgb"}
    assert {row["split"] for row in rows} == {"mock"}

    conditions = [(1.0, ""), *product((0.25, 0.5), ("11", "22", "33"))]
    expected_grid = set(product(
        ("flat", "hierarchical"), ("msp", "energy"), ("global", "within-parent"), conditions,
    ))
    assert {
        (row["classifier"], row["score"], row["scope"], (float(row["coverage"]), row["mask_seed"]))
        for row in rows
    } == expected_grid

    parent_thresholds = defaultdict(set)
    for row in rows:
        key = row["classifier"], row["coverage"], row["mask_seed"]
        parent_thresholds[key].add(row["parent_threshold"])
        assert math.isfinite(float(row["parent_threshold"]))
        assert math.isfinite(float(row["child_threshold"]))
        assert (row["support_a"], row["support_b"], row["support_c"]) == ("4", "2", "2")
        for gate in ("parent", "child"):
            assert int(row[f"{gate}_validation_support"]) == 20
            assert 0.95 <= float(row[f"{gate}_validation_acceptance"]) <= 1.0
        for metric in (
            "child_sfr", "child_auroc", "parent_sfr", "parent_auroc",
            "parent_accuracy_a", "parent_accuracy_b", "routed_child_accuracy_a",
            "joint_known_acceptance",
        ):
            assert 0 <= float(row[metric]) <= 1
        assert 0 <= int(row["predicted_novel_parent"]) <= int(row["predicted_novel_leaf"]) <= 8
    assert all(len(thresholds) == 1 for thresholds in parent_thresholds.values())

    metadata = read_json(mock_output / "run_metadata.json")
    resolved = yaml.safe_load((mock_output / "resolved_config.yaml").read_text(encoding="utf-8"))
    assert (
        metadata["fit_images"], metadata["known_val_images"], metadata["eval_images"],
        metadata["result_rows"],
    ) == (8, 20, 8, 56)
    assert metadata["device"] == resolved["device"] == "cpu"
    assert metadata["feature_batch_size"] == resolved["feature_batch_size"] == 8
    assert metadata["head_seed"] == resolved["head_seed"] == 4777

    (manifest_path,) = (mock_output / "manifests").glob("*.json")
    manifest = read_json(manifest_path)
    assert {row["split_identity"] for row in rows} == {manifest["identity"]} == {
        metadata["split_identity"]
    }
    assert manifest["known_superclass_ids"] == [0, 2]
    assert manifest["known_subclass_ids"] == [4, 16, 33, 56]
    label_counts = defaultdict(Counter)
    for row in manifest["rows"]:
        label_counts[row["role"], row["cohort"]][
            row["superclass_index"], row["subclass_index"]
        ] += 1
    known_labels = ((0, 4), (0, 33), (2, 16), (2, 56))
    assert label_counts == {
        ("fit", None): dict.fromkeys(known_labels, 2),
        ("known_val", None): dict.fromkeys(known_labels, 5),
        ("eval", "A"): dict.fromkeys(known_labels, 1),
        ("eval", "B"): {(0, 44): 2},
        ("eval", "C"): {(1, 9): 2},
    }
    assert len({tuple(row["image_id"]) for row in manifest["rows"]}) == 36
    assert len(list((mock_output / "features").rglob("*.pt"))) == 15


def test_mock_full_view_check_composes_both_novel_routes(mock_output):
    data = read_json(mock_output / "probability_check.json")
    assert data["coverage"] == 1.0
    assert data["cohorts"] == ["A", "B", "C"]
    assert data["parent_ids"] == PARENT_IDS
    assert data["leaf_ids"] == LEAF_IDS
    for level, expected in (("parent", PARENT_PROBS), ("leaf", LEAF_PROBS)):
        for actual, target in zip(data[f"{level}_probs"], expected, strict=True):
            assert sum(actual) == pytest.approx(1.0)
            assert actual == pytest.approx(target)

    assert data["parent_accepted"] == [True, True, False]
    assert data["child_accepted"] == [True, False, True]
    assert data["predicted_parent_ids"] == [0, 0, 3]
    assert data["predicted_leaf_ids"] == [4, 87, 87]

    metrics = data["competition_metrics"]
    assert metrics["decoder"] == "parent-first"
    assert metrics["counts"] == {"a": 1, "b": 1, "c": 1}
    for level, seen_support, loss in (
        ("parent", 2, -math.log(0.8 ** 2) / 3),
        ("leaf", 1, -math.log(0.6 * 0.5) / 3),
    ):
        assert metrics[level] == pytest.approx({
            "overall_accuracy": 1.0,
            "seen_accuracy": 1.0,
            "unseen_accuracy": 1.0,
            "cross_entropy": loss,
            "seen_support": seen_support,
            "unseen_support": 3 - seen_support,
        })


def test_mock_produces_identical_artifacts_from_an_empty_cache(mock_output, tmp_path):
    config, repeat_output = write_config(tmp_path, "mock")
    run_cli("mock", config)
    for name in ("results.csv", "run_metadata.json", "probability_check.json"):
        assert (mock_output / name).read_bytes() == (repeat_output / name).read_bytes()
    (manifest,) = (mock_output / "manifests").glob("*.json")
    assert manifest.read_bytes() == (repeat_output / "manifests" / manifest.name).read_bytes()
    assert {path.name for path in (mock_output / "features").rglob("*.pt")} == {
        path.name for path in (repeat_output / "features").rglob("*.pt")
    }


def test_mock_uses_configured_batches_without_external_inputs(tmp_path, monkeypatch):
    import open_clip
    from torchvision import models

    from src import backbones, run
    from src.data import course

    def forbid_external_inputs(*args, **kwargs):
        pytest.fail("The mock runner attempted to access course images or pretrained weights")

    monkeypatch.setattr(course, "_open_source", forbid_external_inputs)
    monkeypatch.setattr(course.CourseData, "read_image", forbid_external_inputs)
    monkeypatch.setattr(models, "vit_b_16", forbid_external_inputs)
    monkeypatch.setattr(open_clip, "create_model", forbid_external_inputs)

    batches = []
    encode = backbones.FrozenBackbone.encode

    def record_batch(self, images):
        batches.append((str(self.device), len(images)))
        return encode(self, images)

    fit_calls = []
    fit_heads = run.fit_heads

    def record_fit(features, *args, **kwargs):
        fit_calls.append((len(features.image_ids), kwargs["head_seed"], kwargs["device"]))
        return fit_heads(features, *args, **kwargs)

    monkeypatch.setattr(backbones.FrozenBackbone, "encode", record_batch)
    monkeypatch.setattr(run, "fit_heads", record_fit)
    config, output = write_config(
        tmp_path, "mock", data_root="nonexistent-release", feature_batch_size=3, head_seed=20,
    )

    assert run.main(["mock", "--config", str(config)]) == 0
    assert set(batches) == {("cpu", 2), ("cpu", 3)}
    assert fit_calls == [(8, 20, "cpu")]
    assert read_json(output / "run_metadata.json")["feature_batch_size"] == 3


def test_runner_reports_unavailable_thresholds_for_empty_validation(tmp_path):
    from torch import nn

    from src.backbones import FrozenBackbone
    from src.config import load_config
    from src.data.mock import build_mock_course
    from src.run import _run_learned_heads

    config_path, _ = write_config(tmp_path, "mock", mask_seeds=[11])
    config = load_config(config_path)
    mock = build_mock_course(config.split_seed)
    manifest = replace(mock.manifest, rows=tuple(
        row for row in mock.manifest.rows if row.role != "known_val"
    ))
    backbone = FrozenBackbone(nn.Sequential(nn.AdaptiveAvgPool2d(2), nn.Flatten(1)), checkpoint="mock")
    rows = _run_learned_heads(
        config, mock.hierarchy, manifest, mock.read_image, backbone, dataset="mock-v1", head_epochs=1,
    )

    assert len(rows) == 24
    for row in rows:
        for gate in ("parent", "child"):
            assert row[f"{gate}_threshold"] is None
            assert row[f"{gate}_validation_support"] == 0
            assert row[f"{gate}_validation_acceptance"] is None
            assert row[f"{gate}_sfr"] is None
            assert 0 <= row[f"{gate}_auroc"] <= 1
