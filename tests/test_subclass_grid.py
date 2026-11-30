import csv
import gzip
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from io import BytesIO
from itertools import product
from zipfile import ZipFile

import pytest
import torch
import yaml
from PIL import Image
from sklearn.metrics import roc_auc_score

from src.data.course import open_course_data
from src.data.splits import build_course_splits

from test_research_smoke import REPO_ROOT, SmallCLIP, SmallViT, read_rows, result_key


def test_research_child_all_splits_command_has_help():
    process = subprocess.run(
        [sys.executable, "-m", "src.run", "research-child", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert "--all-splits" in process.stdout


def _write_three_holdouts_release(root):
    root.mkdir()
    parents = [(0, "bird"), (1, "dog"), (2, "reptile"), (3, "novel")]
    children = [(child, f"class-{child}") for child in range(18)] + [(87, "novel")]
    labels = []
    with ZipFile(root / "train_images.zip", "w") as archive:
        for child in range(18):
            for index in range(20):
                filename = f"{child:02d}-{index:02d}.jpg"
                image = Image.new("RGB", (8, 8), (13 * child, 12 * index, 80))
                buffer = BytesIO()
                image.save(buffer, format="jpeg")
                archive.writestr(f"train_images/{filename}", buffer.getvalue())
                labels.append((filename, child // 6, child, "Fixture image"))
    for filename, header, rows in (
        ("superclass_mapping.csv", ("index", "class"), parents),
        ("subclass_mapping.csv", ("index", "class"), children),
        ("train_data.csv", ("image", "superclass_index", "subclass_index", "description"), labels),
    ):
        with (root / filename).open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([header, *rows])


def _assert_saved_scores(result, scores):
    validation = [row for row in scores if row["role"] == "known_val"]
    for gate in ("parent", "child"):
        ordered = sorted(float(row[f"{gate}_score"]) for row in validation)
        threshold = float(result[f"{gate}_threshold"])
        assert threshold == ordered[math.ceil(0.95 * len(ordered)) - 1]
        assert int(result[f"{gate}_validation_support"]) == len(ordered)
        assert float(result[f"{gate}_validation_acceptance"]) == pytest.approx(
            sum(score <= threshold for score in ordered) / len(ordered)
        )

    parent_threshold = float(result["parent_threshold"])
    child_threshold = float(result["child_threshold"])
    a = [row for row in scores if row["cohort"] == "A"]
    b = [row for row in scores if row["cohort"] == "B"]
    assert (int(result["support_a"]), int(result["support_b"]), int(result["support_c"])) == (
        len(a), len(b), 0,
    )
    assert float(result["child_sfr"]) == pytest.approx(
        sum(float(row["child_score"]) <= child_threshold for row in b) / len(b)
    )
    assert float(result["child_auroc"]) == pytest.approx(roc_auc_score(
        [0] * len(a) + [1] * len(b), [float(row["child_score"]) for row in a + b],
    ))
    for cohort_name, cohort in (("a", a), ("b", b)):
        assert float(result[f"parent_accuracy_{cohort_name}"]) == pytest.approx(
            sum(row["routed_parent_id"] == row["true_parent_id"] for row in cohort) / len(cohort)
        )
    assert float(result["routed_child_accuracy_a"]) == pytest.approx(
        sum(row["routed_leaf_id"] == row["true_leaf_id"] for row in a) / len(a)
    )
    assert float(result["joint_known_acceptance"]) == pytest.approx(sum(
        float(row["parent_score"]) <= parent_threshold and float(row["child_score"]) <= child_threshold
        for row in a
    ) / len(a))

    for row in scores:
        parent_score, child_score = float(row["parent_score"]), float(row["child_score"])
        assert math.isfinite(parent_score) and math.isfinite(child_score)
        parent, leaf = int(row["routed_parent_id"]), int(row["routed_leaf_id"])
        assert leaf // 6 == parent
        if row["role"] == "known_val":
            assert (row["predicted_parent_id"], row["predicted_leaf_id"]) == ("", "")
            continue
        parent_accepted = parent_score <= parent_threshold
        expected_parent = parent if parent_accepted else 3
        expected_leaf = leaf if parent_accepted and child_score <= child_threshold else 87
        assert (int(row["predicted_parent_id"]), int(row["predicted_leaf_id"])) == (
            expected_parent, expected_leaf,
        )


def test_research_child_all_splits_exports_paired_grid(tmp_path, monkeypatch):
    import open_clip
    from torchvision import models

    from src import features, run

    def tokenize(prompts):
        return torch.tensor([int(prompt.rsplit("-", 1)[1]) for prompt in prompts])

    monkeypatch.setattr(models, "vit_b_16", lambda **kwargs: SmallViT())
    monkeypatch.setattr(open_clip, "create_model", lambda *args, **kwargs: SmallCLIP())
    monkeypatch.setattr(open_clip, "get_tokenizer", lambda name: tokenize)

    prepare_image = features.prepare_image
    masks = {}

    def record_mask(image, image_id, coverage, seed):
        pixels = prepare_image(image, image_id, coverage, seed)
        # These fixture JPEGs have a blue channel that differs from the mask fill.
        visible = frozenset(pixels[2, ::16, ::16].flatten().ne(0.5).nonzero().flatten().tolist())
        assert len(visible) == int(196 * coverage)
        assert masks.setdefault((image_id, coverage, seed), visible) == visible
        return pixels

    monkeypatch.setattr(features, "prepare_image", record_mask)

    extract_features, fit_heads = run.extract_features, run.fit_heads
    pending_fits = {}
    fit_calls = defaultdict(Counter)

    def record_extraction(records, **kwargs):
        batch = extract_features(records, **kwargs)
        if kwargs["role"] == "fit":
            assert kwargs["coverage"] == 1.0
            assert kwargs.get("mask_seed") is None
            pending_fits[id(batch)] = kwargs["backbone"].checkpoint, batch
        return batch

    def record_fit(batch, hierarchy, manifest, **kwargs):
        backbone, extracted = pending_fits.pop(id(batch))
        assert extracted is batch
        assert batch.image_ids == tuple(row.image.image_id for row in manifest.rows if row.role == "fit")
        assert kwargs["epochs"] == 20
        fit_calls[manifest.identity][backbone] += 1
        return fit_heads(batch, hierarchy, manifest, **kwargs)

    monkeypatch.setattr(run, "extract_features", record_extraction)
    monkeypatch.setattr(run, "fit_heads", record_fit)
    release = tmp_path / "release"
    _write_three_holdouts_release(release)
    config = yaml.safe_load((REPO_ROOT / "configs/course.yaml").read_text(encoding="utf-8"))
    config.update(
        device="cpu", data_root="release", output_root="output", feature_batch_size=32,
        mask_seeds=[37, 50, 63],
    )
    config_path = tmp_path / "course.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert run.main(["research-child", "--config", str(config_path), "--all-splits"]) == 0
    finally:
        torch.set_num_threads(threads)

    output = tmp_path / "output/research-child"
    combined = read_rows(output / "results.csv")
    assert len(combined) == 420
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["result_rows"] == 420
    vit = "torchvision:vit_b_16:IMAGENET1K_V1"
    clip = "open_clip:ViT-B-16:openai:quick-gelu"
    setups = {
        (vit, "flat"), (vit, "hierarchical"), (clip, "flat"), (clip, "hierarchical"),
        (clip, "clip-zero-shot"),
    }
    conditions = [(1.0, ""), *product((0.25, 0.5), ("37", "50", "63"))]
    expected = set(product(setups, ("msp", "energy"), ("global", "within-parent"), conditions))
    assert len(expected) == 140

    with open_course_data(release, include_test=False) as course:
        splits = [
            split for split in build_course_splits(course, split_seed=config["split_seed"])
            if split.profile == "research-child"
        ]
        image_ids = {image.image_id for image in course.train}
    assert masks.keys() == set(product(image_ids, (0.25, 0.5), (37, 50, 63))) | {
        (image_id, 1.0, None) for image_id in image_ids
    }
    for image_id, seed in product(image_ids, (37, 50, 63)):
        assert masks[image_id, 0.25, seed] < masks[image_id, 0.5, seed]

    assert [split.name for split in splits] == [f"research-child-{index}" for index in range(3)]
    assert not pending_fits
    assert fit_calls == {split.identity: {vit: 1, clip: 1} for split in splits}
    for split in splits:
        split_dir = output / split.name
        (manifest_path,) = (split_dir / "manifests").glob("*.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["identity"] == split.identity
        assert Counter(row["cohort"] or row["role"] for row in manifest["rows"]) == {
            "fit": 192, "known_val": 24, "A": 24, "B": 120,
        }
        results = read_rows(split_dir / "results.csv")
        assert results == [row for row in combined if row["split"] == split.name]
        assert len(results) == 140
        assert {result_key(row) for row in results} == expected
        assert {row["split_identity"] for row in results} == {split.identity}
        checkpoints = [
            torch.load(path, weights_only=True, map_location="cpu")
            for path in (split_dir / "checkpoints").glob("*.pt")
        ]
        assert len(checkpoints) == 5
        assert {(row["backbone"], row["classifier"]) for row in checkpoints} == setups
        assert {row["split_identity"] for row in checkpoints} == {split.identity}
        assert {row["parent_ids"] for row in checkpoints} == {split.known_superclass_ids}
        assert {row["leaf_ids"] for row in checkpoints} == {split.known_subclass_ids}

        membership = {
            row.image.image_id: (
                row.role, row.cohort or "", row.image.superclass_index, row.image.subclass_index,
            )
            for row in split.rows if row.role in ("eval", "known_val")
        }
        saved_scores = defaultdict(list)
        parent_routes = {}
        with gzip.open(split_dir / "scores.csv.gz", "rt", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                image_id = row["image_partition"], row["image_filename"]
                truth = row["role"], row["cohort"], int(row["true_parent_id"]), int(row["true_leaf_id"])
                assert truth == membership[image_id]
                assert row["split_identity"] == split.identity
                assert int(row["routed_leaf_id"]) in split.known_subclass_ids
                key = result_key(row)
                route_key = (key[0], key[3], image_id)
                route = (row["parent_score"], row["routed_parent_id"], row["routed_leaf_id"])
                assert parent_routes.setdefault(route_key, route) == route
                saved_scores[key].append(row)
        assert set(saved_scores) == expected
        for result in results:
            rows = saved_scores[result_key(result)]
            assert Counter((row["image_partition"], row["image_filename"]) for row in rows) == Counter(
                membership.keys()
            )
            _assert_saved_scores(result, rows)
