import csv
import gzip
import json
import math
import subprocess
import sys
from collections import Counter, defaultdict

import pytest
import torch
import yaml

from src.data.course import open_course_data
from src.data.splits import build_course_splits

from test_research_smoke import REPO_ROOT, SmallCLIP, SmallViT, read_rows, result_key
from test_subclass_grid import _write_three_holdouts_release


def test_research_parent_all_splits_command_has_help():
    process = subprocess.run(
        [sys.executable, "-m", "src.run", "research-parent", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert "--all-splits" in process.stdout


def _assert_parent_metrics(result, scores):
    validation = sorted(float(row["parent_score"]) for row in scores if row["role"] == "known_val")
    threshold = float(result["parent_threshold"])
    assert threshold == validation[math.ceil(0.95 * len(validation)) - 1]
    assert int(result["parent_validation_support"]) == len(validation)
    assert float(result["parent_validation_acceptance"]) == pytest.approx(
        sum(score <= threshold for score in validation) / len(validation)
    )

    cohorts = {cohort: [row for row in scores if row["cohort"] == cohort] for cohort in "ABC"}
    for cohort, rows in cohorts.items():
        assert int(result[f"support_{cohort.lower()}"]) == len(rows)
        if cohort in "AB":
            assert float(result[f"parent_accuracy_{cohort.lower()}"]) == pytest.approx(
                sum(row["routed_parent_id"] == row["true_parent_id"] for row in rows) / len(rows)
            )
    known = [float(row["parent_score"]) for row in cohorts["A"] + cohorts["B"]]
    novel = [float(row["parent_score"]) for row in cohorts["C"]]
    assert float(result["parent_sfr"]) == pytest.approx(
        sum(score <= threshold for score in novel) / len(novel)
    )
    # AUROC is the probability that a C score outranks an A/B score, with half credit for ties.
    pair_credit = sum((c > ab) + 0.5 * (c == ab) for c in novel for ab in known)
    assert float(result["parent_auroc"]) == pytest.approx(pair_credit / (len(novel) * len(known)))

    decisions = [row for row in scores if row["role"] == "eval"]
    for row in decisions:
        assert row["predicted_parent_id"] == (
            row["routed_parent_id"] if float(row["parent_score"]) <= threshold else "3"
        )
    assert int(result["predicted_novel_parent"]) == sum(row["predicted_parent_id"] == "3" for row in decisions)


def test_research_parent_all_splits_exports_parent_only_results(tmp_path, monkeypatch):
    import open_clip
    from torchvision import models

    from src import run

    release = tmp_path / "release"
    _write_three_holdouts_release(release)
    config = yaml.safe_load((REPO_ROOT / "configs/course.yaml").read_text(encoding="utf-8"))
    config.update(device="cpu", data_root="release", output_root="output", feature_batch_size=32)
    config_path = tmp_path / "course.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with open_course_data(release, include_test=False) as course:
        splits = {
            split.identity: split for split in build_course_splits(course, split_seed=config["split_seed"])
            if split.profile == "research-parent"
        }
        parents_by_leaf = course.hierarchy.parent_by_subclass
    assert {split.name for split in splits.values()} == {f"research-parent-{index}" for index in range(3)}

    prompt_lists = []

    def tokenize(prompts):
        prompt_lists.append(tuple(prompts))
        return torch.tensor([int(prompt.rsplit("-", 1)[1]) for prompt in prompts])

    monkeypatch.setattr(models, "vit_b_16", lambda **kwargs: SmallViT())
    monkeypatch.setattr(open_clip, "create_model", lambda *args, **kwargs: SmallCLIP())
    monkeypatch.setattr(open_clip, "get_tokenizer", lambda name: tokenize)

    extract_features, fit_heads = run.extract_features, run.fit_heads
    extractions = Counter()
    fits = Counter()

    def record_extraction(records, **kwargs):
        assert kwargs["coverage"] == 1.0
        assert kwargs.get("mask_seed") is None
        extractions[kwargs["split_identity"], kwargs["backbone"].checkpoint, kwargs["role"]] += 1
        return extract_features(records, **kwargs)

    def record_fit(batch, hierarchy, manifest, **kwargs):
        split = splits[manifest.identity]
        fit_rows = [row for row in split.rows if row.role == "fit"]
        assert batch.image_ids == tuple(row.image.image_id for row in fit_rows)
        assert {row.image.superclass_index for row in fit_rows} == set(range(3)) - {split.split_index}
        assert {row.image.subclass_index for row in fit_rows} == set(split.known_subclass_ids)
        assert kwargs["epochs"] == 20
        fits[manifest.identity] += 1
        return fit_heads(batch, hierarchy, manifest, **kwargs)

    def unexpected_child_scores(*args, **kwargs):
        pytest.fail("Parent rotations must not compute child novelty scores")

    monkeypatch.setattr(run, "extract_features", record_extraction)
    monkeypatch.setattr(run, "fit_heads", record_fit)
    monkeypatch.setattr(run, "score_children", unexpected_child_scores)

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        assert run.main(["research-parent", "--config", str(config_path), "--all-splits"]) == 0
    finally:
        torch.set_num_threads(threads)

    output = tmp_path / "output/research-parent"
    combined = read_rows(output / "results.csv")
    assert len(combined) == 15
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["result_rows"] == 15
    assert metadata["split_identities"] == {split.name: split.identity for split in splits.values()}
    assert metadata["conditions"] == [{"coverage": 1.0, "mask_seed": None}]

    vit = "torchvision:vit_b_16:IMAGENET1K_V1"
    clip = "open_clip:ViT-B-16:openai:quick-gelu"
    setups = {
        (vit, "flat"), (vit, "hierarchical"), (clip, "flat"), (clip, "hierarchical"),
        (clip, "clip-zero-shot"),
    }
    expected = {(setup, "msp", "global", (1.0, "")) for setup in setups}
    assert extractions == {
        (identity, backbone, role): 1 for identity in splits for backbone in (vit, clip)
        for role in ("fit", "known_val", "eval")
    }
    assert fits == dict.fromkeys(splits, 2)
    assert prompt_lists == [
        tuple(config["prompt_template"].format(label=f"class-{leaf}") for leaf in split.known_subclass_ids)
        for split in splits.values()
    ]

    for split in splits.values():
        retained_parents = set(range(3)) - {split.split_index}
        assert set(split.known_superclass_ids) == retained_parents
        assert {parents_by_leaf[leaf] for leaf in split.known_subclass_ids} == retained_parents
        split_dir = output / split.name
        (manifest_path,) = (split_dir / "manifests").glob("*.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["identity"] == split.identity
        assert Counter(row["cohort"] or row["role"] for row in manifest["rows"]) == {
            "fit": 128, "known_val": 16, "A": 16, "B": 80, "C": 120,
        }
        telemetry = json.loads((split_dir / "run_metadata.json").read_text(encoding="utf-8"))
        assert telemetry["split_identity"] == split.identity
        assert telemetry["conditions"] == metadata["conditions"]
        assert telemetry["result_rows"] == 5
        assert {row["checkpoint"] for row in telemetry["backbones"]} == {vit, clip}

        results = read_rows(split_dir / "results.csv")
        assert results == [row for row in combined if row["split"] == split.name]
        assert len(results) == 5
        assert {result_key(row) for row in results} == expected
        assert {row["split_identity"] for row in results} == {split.identity}
        assert {int(row["held_out_parent_id"]) for row in results} == {split.split_index}
        assert not any(field.startswith("child_") or "leaf" in field for field in results[0])

        checkpoints = [
            torch.load(path, weights_only=True, map_location="cpu")
            for path in (split_dir / "checkpoints").glob("*.pt")
        ]
        assert len(checkpoints) == 5
        assert {(row["backbone"], row["classifier"]) for row in checkpoints} == setups
        assert {row["split_identity"] for row in checkpoints} == {split.identity}
        assert {tuple(row["parent_ids"]) for row in checkpoints} == {split.known_superclass_ids}
        assert {tuple(row["leaf_ids"]) for row in checkpoints} == {split.known_subclass_ids}

        membership = {
            row.image.image_id: (row.role, row.cohort or "", row.image.superclass_index, row.image.subclass_index)
            for row in split.rows if row.role in ("eval", "known_val")
        }
        saved_scores = defaultdict(list)
        with gzip.open(split_dir / "scores.csv.gz", "rt", newline="", encoding="utf-8") as stream:
            rows = csv.DictReader(stream)
            assert {"child_score", "routed_leaf_id", "predicted_leaf_id"}.isdisjoint(rows.fieldnames)
            for row in rows:
                image_id = row["image_partition"], row["image_filename"]
                truth = row["role"], row["cohort"], int(row["true_parent_id"]), int(row["true_leaf_id"])
                assert truth == membership[image_id]
                assert row["split"] == split.name and row["split_identity"] == split.identity
                assert int(row["routed_parent_id"]) in retained_parents
                assert 0 <= float(row["parent_score"]) <= 0.5 + 1e-6
                if row["role"] == "known_val":
                    assert row["predicted_parent_id"] == ""
                saved_scores[result_key(row)].append(row)
        assert set(saved_scores) == expected
        for result in results:
            rows = saved_scores[result_key(result)]
            assert Counter((row["image_partition"], row["image_filename"]) for row in rows) == Counter(
                membership.keys()
            )
            _assert_parent_metrics(result, rows)
