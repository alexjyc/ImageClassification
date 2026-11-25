import csv
import json
import math
import subprocess
import sys
from collections import Counter
from io import BytesIO
from itertools import product
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch
import yaml
from PIL import Image
from torch import nn
from torch.nn import functional as F

from src.data.course import CourseData, open_course_data
from src.data.splits import build_course_splits
from src.heads import ClassLayout


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_research_child_smoke_command_has_help():
    process = subprocess.run(
        [sys.executable, "-m", "src.run", "research-child", "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert process.returncode == 0, process.stderr
    assert "--split" in process.stdout
    assert "--smoke" in process.stdout


def write_course_release(root):
    root.mkdir()
    parents = [(0, "bird"), (1, "dog"), (2, "reptile"), (3, "novel")]
    children = [(child, f"class-{child}") for child in range(12)] + [(87, "novel")]
    labels = []
    with ZipFile(root / "train_images.zip", "w") as archive:
        for child in range(12):
            for index in range(30):
                filename = f"{child:02d}-{index:02d}.jpg"
                image = Image.new("RGB", (8, 8), (20 * child, 8 * index, 80))
                buffer = BytesIO()
                image.save(buffer, format="jpeg")
                archive.writestr(f"train_images/{filename}", buffer.getvalue())
                labels.append((filename, child // 4, child, "Fixture image"))
    for filename, header, rows in (
        ("superclass_mapping.csv", ("index", "class"), parents),
        ("subclass_mapping.csv", ("index", "class"), children),
        ("train_data.csv", ("image", "superclass_index", "subclass_index", "description"), labels),
    ):
        with (root / filename).open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([header, *rows])


class SmallViT(nn.Module):
    def __init__(self):
        super().__init__()
        self.heads = nn.Identity()

    def forward(self, images):
        return self.heads(images.mean(dim=(2, 3)))


class SmallCLIP(nn.Module):
    def __init__(self):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.tensor(5.0).log())
        self.visual = nn.Identity()
        self.visual.preprocess_cfg = {"mean": (0.2, 0.3, 0.4), "std": (0.5, 0.6, 0.7)}

    def encode_image(self, images, *, normalize):
        vectors = images.mean(dim=(2, 3))
        return F.normalize(vectors) if normalize else vectors

    def encode_text(self, tokens, *, normalize):
        labels = tokens.float()
        vectors = torch.stack((labels.cos(), labels.sin(), torch.ones_like(labels)), dim=1)
        return F.normalize(vectors) if normalize else vectors


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def result_key(row):
    return (
        (row["backbone"], row["classifier"]),
        row["score"],
        row["scope"],
        (float(row["coverage"]), row["mask_seed"]),
    )


def test_research_child_smoke_reuses_course_features_on_rerun(tmp_path, monkeypatch):
    import open_clip
    from torchvision import models

    from src import run

    def tokenize(prompts):
        return torch.tensor([int(prompt.rsplit("-", 1)[1]) for prompt in prompts])

    monkeypatch.setattr(models, "vit_b_16", lambda **kwargs: SmallViT())
    monkeypatch.setattr(open_clip, "create_model", lambda *args, **kwargs: SmallCLIP())
    monkeypatch.setattr(open_clip, "get_tokenizer", lambda name: tokenize)
    release = tmp_path / "release"
    write_course_release(release)
    config = yaml.safe_load((REPO_ROOT / "configs/course.yaml").read_text(encoding="utf-8"))
    config.update(
        device="cpu", data_root="release", output_root="output", feature_batch_size=7,
        mask_seeds=[37, 50, 63],
    )
    config_path = tmp_path / "course.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    args = ["research-child", "--config", str(config_path), "--split", "0", "--smoke"]
    output = tmp_path / "output/smoke/research-child-0"

    assert run.main(args) == 0
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["device"] == "cpu"
    assert metadata["feature_batch_size"] == 7
    assert 0 < metadata["head_epochs"] < 20
    assert metadata["head_batch_size"] > 0
    assert metadata["runtime_seconds"] > 0
    assert (
        metadata["fit_images"], metadata["known_val_images"], metadata["eval_images"],
        metadata["result_rows"],
    ) == (12, 12, 24, 40)
    assert sorted(backbone["decoded_images"] for backbone in metadata["backbones"]) == [84, 84]

    (manifest_path,) = (output / "manifests").glob("*.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["known_superclass_ids"] == [0, 1, 2]
    assert manifest["identity"] == metadata["split_identity"]
    groups = Counter((row["role"], row["subclass_index"]) for row in manifest["rows"])
    assert len(groups) == 24
    assert set(groups.values()) == {2}
    with open_course_data(release, include_test=False) as course:
        full_split = build_course_splits(course, split_seed=config["split_seed"])[0]
        layout = ClassLayout.from_split(course.hierarchy, full_split)
    assert metadata["source_split_identity"] == full_split.identity
    full_roles = {row.image.image_id: (row.role, row.cohort) for row in full_split.rows}
    assert len({tuple(row["image_id"]) for row in manifest["rows"]}) == 48
    assert all(
        full_roles[tuple(row["image_id"])] == (row["role"], row["cohort"])
        for row in manifest["rows"]
    )

    supervised = "torchvision:vit_b_16:IMAGENET1K_V1"
    clip = "open_clip:ViT-B-16:openai:quick-gelu"
    setups = {
        (supervised, "flat"), (supervised, "hierarchical"),
        (clip, "flat"), (clip, "hierarchical"), (clip, "clip-zero-shot"),
    }
    expected = set(product(
        setups, ("msp", "energy"), ("global", "within-parent"), ((0.5, "37"), (1.0, "")),
    ))
    results = read_rows(output / "results.csv")
    assert len(results) == len(expected) == 40
    assert {result_key(row) for row in results} == expected
    assert {row["split_identity"] for row in results} == {manifest["identity"]}
    for row in results:
        assert (row["support_a"], row["support_b"], row["support_c"]) == ("12", "12", "0")
        assert (row["parent_sfr"], row["parent_auroc"]) == ("", "")
        for gate in ("parent", "child"):
            assert int(row[f"{gate}_validation_support"]) == 12
            assert float(row[f"{gate}_validation_acceptance"]) == 1.0
        for field in (
            "parent_threshold", "child_threshold", "child_sfr", "child_auroc",
            "parent_accuracy_a", "parent_accuracy_b", "routed_child_accuracy_a",
            "joint_known_acceptance",
        ):
            assert math.isfinite(float(row[field]))

    eval_rows = {
        tuple(row["image_id"]): row for row in manifest["rows"] if row["role"] == "eval"
    }
    predictions = read_rows(output / "predictions.csv")
    assert len(predictions) == 960
    assert {
        (result_key(row), (row["image_partition"], row["image_filename"])) for row in predictions
    } == set(product(expected, eval_rows))
    for row in predictions:
        target = eval_rows[row["image_partition"], row["image_filename"]]
        assert (int(row["true_parent_id"]), int(row["true_leaf_id"]), row["cohort"]) == (
            target["superclass_index"], target["subclass_index"], target["cohort"],
        )
        assert math.isfinite(float(row["parent_score"]))
        assert math.isfinite(float(row["child_score"]))
        parent, leaf = int(row["predicted_parent_id"]), int(row["predicted_leaf_id"])
        assert parent in (0, 1, 2, 3)
        assert leaf in (*manifest["known_subclass_ids"], 87)
        assert leaf == 87 or leaf // 4 == parent

    checkpoints = {
        path: torch.load(path, weights_only=True, map_location="cpu")
        for path in (output / "checkpoints").glob("*.pt")
    }
    assert len(checkpoints) == 5
    assert {(saved["backbone"], saved["classifier"]) for saved in checkpoints.values()} == setups
    for path, saved in checkpoints.items():
        assert saved["split_identity"] == manifest["identity"]
        assert saved["state_dict"]
        assert all(tensor.isfinite().all() for tensor in saved["state_dict"].values())
        rng_state = torch.random.get_rng_state()
        with torch.inference_mode():
            model = run.load_classifier_checkpoint(
                path, layout, split_identity=manifest["identity"], device="cpu",
            )
            assert model(torch.tensor([[0.2, 0.4, 0.6]])).leaf_logits.isfinite().all()
        assert torch.equal(torch.random.get_rng_state(), rng_state)

    features = sorted(output.rglob("features/*.pt"))
    assert len(features) == 10
    for path in features:
        saved = torch.load(path, weights_only=True, map_location="cpu")
        assert len(saved["image_ids"]) == len(saved["embeddings"])
        assert saved["embeddings"].isfinite().all()
    cache_times = {path: path.stat().st_mtime_ns for path in features}
    artifact_paths = [output / "results.csv", output / "predictions.csv", manifest_path]
    original = {path: path.read_bytes() for path in artifact_paths}

    def unexpected_read(self, record):
        pytest.fail(f"The cached smoke run decoded {record.image_id}")

    monkeypatch.setattr(CourseData, "read_image", unexpected_read)
    assert run.main(args) == 0
    assert {path: path.read_bytes() for path in artifact_paths} == original
    assert {path: path.stat().st_mtime_ns for path in output.rglob("features/*.pt")} == cache_times
    repeated = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert repeated["split_identity"] == metadata["split_identity"]
    assert sorted(backbone["decoded_images"] for backbone in repeated["backbones"]) == [0, 0]
