import csv
import gzip
import json
import math
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, replace
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch
import yaml
from PIL import Image

from src.calibrate import HardPredictions, LogisticCalibrator, OpenSetProbabilities
from src.competition import validate_image_ids, write_competition_outputs
from src.data.course import CourseHierarchy, open_course_data
from test_research_smoke import SmallViT


REPO_ROOT = Path(__file__).resolve().parents[1]
IMAGE_IDS = ("z.jpg", "a.jpg", "m.jpg")


def test_competition_cli_runs_with_help():
    process = subprocess.run(
        [sys.executable, "-m", "src.run", "competition", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert "--config" in process.stdout


@pytest.mark.parametrize(
    "actual",
    [
        ("a.jpg", "z.jpg"),
        ("z.jpg", "z.jpg"),
        ("z.jpg", "b.jpg"),
        ("z.jpg",),
        ("z.jpg", "a.jpg", "b.jpg"),
    ],
    ids=["reordered", "duplicate", "replacement", "missing", "extra"],
)
def test_competition_rejects_misaligned_image_ids(actual):
    expected = ("z.jpg", "a.jpg")
    validate_image_ids(expected, expected)
    with pytest.raises(ValueError):
        validate_image_ids(actual, expected)


def test_competition_rejects_duplicate_expected_image_ids():
    with pytest.raises(ValueError):
        validate_image_ids(("z.jpg", "z.jpg"), ("z.jpg", "z.jpg"))


@pytest.fixture
def hierarchy():
    return CourseHierarchy(
        {0: "bird", 1: "dog", 2: "reptile", 3: "novel"},
        {**{child: f"class-{child}" for child in range(87)}, 87: "novel"},
        {child: child // 29 for child in range(87)},
    )


@pytest.fixture
def hard():
    return HardPredictions(
        torch.tensor([1, 3, 0]), torch.tensor([33, 87, 87]),
        torch.tensor([True, False, True]), torch.tensor([True, True, False]),
    )


@pytest.fixture
def probabilities():
    parent = torch.tensor([[0.0, 0.75, 0.0, 0.25], [0, 0, 0, 1], [0.75, 0, 0, 0.25]])
    leaf = torch.zeros((3, 88))
    leaf[0, 33] = 0.625
    leaf[:, 87] = torch.tensor([0.375, 1, 1])
    return OpenSetProbabilities(tuple(range(4)), tuple(range(88)), parent, leaf)


def test_competition_writes_internal_predictions_in_exact_image_and_class_order(
    tmp_path, hierarchy, hard, probabilities,
):
    write_competition_outputs(tmp_path, IMAGE_IDS, IMAGE_IDS, hierarchy, hard, probabilities)

    with (tmp_path / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        assert list(csv.reader(stream)) == [
            ["image", "superclass_index", "subclass_index"],
            ["z.jpg", "1", "33"],
            ["a.jpg", "3", "87"],
            ["m.jpg", "0", "87"],
        ]
    with gzip.open(tmp_path / "probabilities.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ["image", "superclass_probabilities", "subclass_probabilities"]
        rows = list(reader)
    assert [row["image"] for row in rows] == ["z.jpg", "a.jpg", "m.jpg"]
    assert [json.loads(row["superclass_probabilities"]) for row in rows] == [
        [0, 0.75, 0, 0.25], [0, 0, 0, 1], [0.75, 0, 0, 0.25],
    ]
    assert [json.loads(row["subclass_probabilities"]) for row in rows] == [
        [0] * 33 + [0.625] + [0] * 53 + [0.375], [0] * 87 + [1], [0] * 87 + [1],
    ]
    assert {path.name for path in tmp_path.iterdir()} == {"predictions.csv", "probabilities.csv.gz"}


def test_competition_writes_hard_predictions_when_calibration_is_unavailable(
    tmp_path, hierarchy, hard, probabilities,
):
    write_competition_outputs(tmp_path, IMAGE_IDS, IMAGE_IDS, hierarchy, hard, probabilities)
    write_competition_outputs(tmp_path, IMAGE_IDS, IMAGE_IDS, hierarchy, hard, None)

    assert {path.name for path in tmp_path.iterdir()} == {"predictions.csv"}


def test_competition_rejects_reordered_output_before_writing(tmp_path, hierarchy, hard, probabilities):
    with pytest.raises(ValueError):
        write_competition_outputs(tmp_path, IMAGE_IDS[::-1], IMAGE_IDS, hierarchy, hard, probabilities)

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("parent_ids", "leaf_ids"),
    [
        pytest.param(None, [33, 87, 87], id="unsupported-parent"),
        pytest.param([1, 3, 0], None, id="unsupported-child"),
        pytest.param([1, 3], [33, 87], id="missing-row"),
        pytest.param([4, 3, 0], [33, 87, 87], id="parent-range"),
        pytest.param([1, 3, 0], [88, 87, 87], id="leaf-range"),
        pytest.param([1.5, 3, 0], [33, 87, 87], id="fractional-label"),
        pytest.param([0, 3, 0], [33, 87, 87], id="unrelated-parent"),
        pytest.param([3, 3, 0], [33, 87, 87], id="novel-parent-with-known-leaf"),
    ],
)
def test_competition_rejects_invalid_hard_predictions(
    tmp_path, hierarchy, hard, parent_ids, leaf_ids,
):
    invalid = replace(
        hard,
        parent_ids=None if parent_ids is None else torch.tensor(parent_ids),
        leaf_ids=None if leaf_ids is None else torch.tensor(leaf_ids),
    )
    with pytest.raises(ValueError):
        write_competition_outputs(tmp_path, IMAGE_IDS, IMAGE_IDS, hierarchy, invalid, None)

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("parent_ids", (1, 0, 2, 3)),
        ("leaf_ids", (1, 0, *range(2, 88))),
        ("parent_probs", torch.ones((3, 3)) / 3),
        ("leaf_probs", torch.ones((3, 87)) / 87),
        ("parent_probs", torch.ones((2, 4)) / 4),
    ],
    ids=["parent-order", "leaf-order", "parent-width", "leaf-width", "missing-row"],
)
def test_competition_rejects_probability_shape_and_column_mismatches(
    tmp_path, hierarchy, hard, probabilities, field, invalid,
):
    with pytest.raises(ValueError):
        write_competition_outputs(
            tmp_path, IMAGE_IDS, IMAGE_IDS, hierarchy, hard, replace(probabilities, **{field: invalid}),
        )

    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "parent_row",
    [
        [float("nan"), 0.75, 0, 0.25],
        [float("inf"), 0.75, 0, 0.25],
        [-0.25, 1, 0, 0.25],
        [0, 0.625, 0, 0.25],
        [0, 0.5, 0, 0.5],
    ],
    ids=["nan", "infinity", "negative", "unnormalized", "novel-parent-exceeds-novel-leaf"],
)
def test_competition_rejects_invalid_probability_values(
    tmp_path, hierarchy, hard, probabilities, parent_row,
):
    probabilities.parent_probs[0] = torch.tensor(parent_row)
    with pytest.raises(ValueError):
        write_competition_outputs(tmp_path, IMAGE_IDS, IMAGE_IDS, hierarchy, hard, probabilities)

    assert not list(tmp_path.iterdir())


def _write_release(root, hierarchy):
    def jpeg(color):
        buffer = BytesIO()
        Image.new("RGB", (8, 8), color).save(buffer, format="jpeg")
        return buffer.getvalue()

    root.mkdir()
    labels = []
    with ZipFile(root / "train_images.zip", "w") as archive:
        for child, parent in hierarchy.parent_by_subclass.items():
            for index in range(10):
                filename = f"{child:02d}-{index:02d}.jpg"
                archive.writestr(
                    f"train_images/{filename}", jpeg((2 * child, 16 * index, 80)),
                )
                labels.append((filename, parent, child, "Fixture image"))
    with ZipFile(root / "test_images.zip", "w") as archive:
        for index, filename in enumerate(IMAGE_IDS):
            archive.writestr(f"test_images/{filename}", jpeg((220, 20 * index, 100)))

    for filename, header, rows in (
        ("superclass_mapping.csv", ("index", "class"), hierarchy.superclass_names.items()),
        ("subclass_mapping.csv", ("index", "class"), hierarchy.subclass_names.items()),
        ("train_data.csv", ("image", "superclass_index", "subclass_index", "description"), labels),
        ("example_test_predictions.csv", ("image", "superclass_index", "subclass_index"),
         [("extra.jpg", 0, 0), ("z.jpg", 1, 42), ("a.jpg", 0, 0), ("m.jpg", 3, 87)]),
    ):
        with (root / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)


def test_competition_cli_fits_selected_full_view_model_and_scores_archive(
    tmp_path, monkeypatch, hierarchy,
):
    from torchvision import models

    from src import competition_selection, run

    monkeypatch.setattr(models, "vit_b_16", lambda **kwargs: SmallViT())
    monkeypatch.setattr(run, "COURSE_TEST_IMAGES", 3)
    setup = {"backbone": "torchvision:vit_b_16:IMAGENET1K_V1", "classifier": "flat"}
    variant = {"score": "energy", "scope": "within-parent"}
    output_root = tmp_path / "output"
    release = tmp_path / "release"
    _write_release(release, hierarchy)

    config = yaml.safe_load((REPO_ROOT / "configs/course.yaml").read_text(encoding="utf-8"))
    config.update(
        device="cpu", data_root="release", output_root="output", feature_batch_size=32, coverage=0.5,
    )
    with open_course_data(release, include_test=False) as course:
        revision = f"course-train:{course.image_revision(course.train)}"
    selected = {
        "selected": {**setup, **variant},
        "criterion": "Fixture selection",
        "candidates": [],
        "inputs": {
            "dataset_revision": revision, "head_seed": config["head_seed"], "split_seed": config["split_seed"],
        },
    }

    def select(evidence_root):
        assert evidence_root == output_root
        return selected

    monkeypatch.setattr(competition_selection, "select_competition_setup", select)
    config_path = tmp_path / "course.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    proxy_dir = output_root / "competition-dev"
    proxy_dir.mkdir(parents=True)
    calibrator = asdict(LogisticCalibrator(0.0, 1.0, 0.0, 0.0, 1.0, 12, 12, 0.0, 1.0))
    (proxy_dir / "calibrators.json").write_text(
        json.dumps({
            "parent": [
                {**setup, "classifier": "hierarchical", "calibrator": None},
                {**setup, "calibrator": calibrator},
            ],
            "child": [
                {**setup, **variant, "scope": "global", "calibrator": None},
                {**setup, **variant, "calibrator": calibrator},
            ],
        }),
        encoding="utf-8",
    )

    args = ["competition", "--config", str(config_path)]
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert run.main(args) == 0
    finally:
        torch.set_num_threads(threads)

    output = output_root / "competition"
    saved_selection = json.loads((output / "model_selection.json").read_text(encoding="utf-8"))
    assert saved_selection["selected"] == {**setup, **variant}
    thresholds = json.loads((output / "thresholds.json").read_text(encoding="utf-8"))
    for gate in ("parent", "child"):
        assert thresholds[gate]["support"] == 87
        assert 0.95 <= thresholds[gate]["validation_acceptance"] <= 1.0
        assert math.isfinite(thresholds[gate]["value"])
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["test_images"] == 3
    assert metadata["coverage"] == 1.0
    assert metadata["mask_seed"] is None
    assert metadata["example_extra_ids"] == 1
    assert metadata["example_archive_order_matches"] is False
    assert metadata["probabilities_available"] is True
    assert metadata["evaluation_scope"] == "local_project"
    assert metadata["archive_metrics"] is None
    (manifest_path,) = (output / "manifests").glob("*.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["known_superclass_ids"] == [0, 1, 2]
    assert manifest["known_subclass_ids"] == list(range(87))
    assert Counter(row["role"] for row in manifest["rows"]) == {"fit": 783, "known_val": 87, "test": 3}
    assert [
        (row["image_id"], row["superclass_index"], row["subclass_index"])
        for row in manifest["rows"] if row["role"] == "test"
    ] == [
        (["test", "a.jpg"], None, None),
        (["test", "m.jpg"], None, None),
        (["test", "z.jpg"], None, None),
    ]

    with (output / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    assert [row["image"] for row in predictions] == ["a.jpg", "m.jpg", "z.jpg"]
    for row in predictions:
        parent, child = int(row["superclass_index"]), int(row["subclass_index"])
        assert 0 <= parent <= 3 and 0 <= child <= 87
        assert child == 87 or child // 29 == parent

    with gzip.open(output / "probabilities.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        probabilities = list(csv.DictReader(stream))
    assert [row["image"] for row in probabilities] == ["a.jpg", "m.jpg", "z.jpg"]
    for row in probabilities:
        parent = json.loads(row["superclass_probabilities"])
        leaf = json.loads(row["subclass_probabilities"])
        assert (len(parent), len(leaf)) == (4, 88)
        for vector in (parent, leaf):
            assert all(math.isfinite(value) and 0 <= value <= 1 for value in vector)
            assert sum(vector) == pytest.approx(1)
        assert parent[3] == pytest.approx(0.5)
        assert leaf[87] == pytest.approx(0.75)
