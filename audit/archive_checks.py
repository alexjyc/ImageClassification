"""Independently audit the final full-view archive and optionally replay its raw JPEGs."""

import argparse
from collections import defaultdict
import csv
import gzip
from hashlib import file_digest, sha256
import json
from math import ceil, log
from pathlib import Path, PurePosixPath
from statistics import mean
from zipfile import ZipFile

import numpy as np
import torch
from torch.nn import functional as F

PARENT_NOVEL, LEAF_NOVEL = 3, 87
SETUP = ("backbone", "classifier", "score", "scope")
FINAL_SETUP = ("torchvision:vit_b_16:IMAGENET1K_V1", "flat", "energy", "within-parent")
TEST_COUNT, VAL_COUNT, FIT_COUNT = 11180, 606, 5682
PARENT_GATE_ATOL, CHILD_GATE_ATOL = 2e-6, 2e-5
RAW_PROB_ATOL = 2e-5


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def _digest(path, opener=open):
    with opener(path, "rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _inventory(path):
    members = {}
    with ZipFile(path) as archive:
        for member in archive.namelist():
            name = PurePosixPath(member)
            if name.parts[0] != path.stem or name.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            if any(part.startswith(".") for part in name.parts[1:]):
                continue
            _require(name.name not in members, f"Duplicate JPEG basename {name.name} in {path}")
            members[name.name] = member
        digest = sha256()
        for filename in sorted(members):
            with archive.open(members[filename]) as stream:
                digest.update(file_digest(stream, "sha256").digest())
    return members, digest.hexdigest()


def _training(data, train_members):
    train = {}
    owners = {}
    for row in _csv(data / "train_data.csv"):
        name = row["image"]
        parent, leaf = int(row["superclass_index"]), int(row["subclass_index"])
        _require(name not in train, f"Duplicate training label for {name}")
        train[name] = (parent, leaf)
        _require(owners.setdefault(leaf, parent) == parent, f"Conflicting owners for leaf {leaf}")
    _require(train.keys() == train_members.keys(), "Training CSV and ZIP IDs disagree")
    for level, novel in (("superclass", PARENT_NOVEL), ("subclass", LEAF_NOVEL)):
        rows = list(_csv(data / f"{level}_mapping.csv"))
        _require(
            sorted(int(row["index"]) for row in rows) == list(range(novel + 1))
            and [int(row["index"]) for row in rows if row["class"] == "novel"] == [novel],
            f"Invalid {level} mapping",
        )
    _require(set(owners) == set(range(LEAF_NOVEL)) and set(owners.values()) == set(range(PARENT_NOVEL)),
             "Training labels disagree with mapping CSVs")
    return train, np.array([owners[leaf] for leaf in range(LEAF_NOVEL)])


def _manifest(output, metadata, test_ids, train):
    manifest = _json(output / metadata["manifest"])
    identity = manifest.pop("identity")
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    _require(identity == metadata["split_identity"] == sha256(canonical).hexdigest(),
             "Final manifest content hash disagrees with run metadata")
    _require(manifest["profile"] == "competition" and manifest["split_index"] is None
             and manifest["known_superclass_ids"] == list(range(PARENT_NOVEL))
             and manifest["known_subclass_ids"] == list(range(LEAF_NOVEL)),
             "Invalid final manifest layout")
    by_leaf = defaultdict(list)
    for name, (_, leaf) in train.items():
        by_leaf[leaf].append(name)
    seed = manifest["split_seed"]
    known_val = sorted(
        name for names in by_leaf.values()
        for name in sorted(names, key=lambda name: (sha256(f"{seed}:course:train:{name}".encode()).digest(), name))
        [:len(names) // 10]
    )
    val_set = set(known_val)
    expected = [(("test", name), "test", None, None) for name in test_ids]
    expected += [(("train", name), "known_val" if name in val_set else "fit", *train[name])
                 for name in sorted(train)]
    actual = [(tuple(row["image_id"]), row["role"], row["superclass_index"], row["subclass_index"])
              for row in manifest["rows"]]
    _require(actual == expected and all(row["cohort"] is None for row in manifest["rows"])
             and len(known_val) == metadata["known_val_images"] == VAL_COUNT
             and len(train) - len(known_val) == metadata["fit_images"] == FIT_COUNT,
             "Final manifest disagrees with the course ZIPs, labels, or fit/validation split rule")
    return seed, known_val


def _selector(course_output, metadata, split_seed, train):
    evidence = _json(course_output / "competition/model_selection.json")
    choice = evidence["selected"]
    inputs = evidence["inputs"]
    files = {
        "competition-dev": "composed_probabilities.csv.gz",
        "research-parent": "results.csv",
        "research-child": "results.csv",
    }
    expected_paths = {f"{profile}/{name}" for profile, table in files.items()
                      for name in (table, "run_metadata.json", "resolved_config.yaml")}
    _require(inputs["sha256"].keys() == expected_paths, "Selector source coverage is incomplete")
    for path, expected in inputs["sha256"].items():
        _require(_digest(course_output / path) == expected, f"Selector input hash mismatch for {path}")
    _require((inputs["dataset_revision"], inputs["split_seed"], inputs["head_seed"])
             == (metadata["dataset_revision"], split_seed, metadata["head_seed"]),
             "Selector data or seeds disagree with final model")
    _require(tuple(choice[field] for field in SETUP) == tuple(metadata[field] for field in SETUP)
             == FINAL_SETUP, "Archive checkpoint setup disagrees with recorded selection")

    proxy = course_output / "competition-dev" / files["competition-dev"]
    truth = defaultdict(dict)
    losses = defaultdict(lambda: ([], []))
    for row in _csv(proxy):
        key = tuple(row[field] for field in SETUP)
        image, fold, cohort = row["image_filename"], row["fold"], row["cohort"]
        original = int(row["true_parent_id"]), int(row["true_leaf_id"])
        _require(row["image_partition"] == "train" and image not in truth[key]
                 and train.get(image) == original and cohort in ("A", "B", "C")
                 and row["split_identity"] == inputs["split_identities"]["competition-dev"][f"competition-dev-{fold}"],
                 f"Invalid labeled selector input for {key} / {image}")
        truth[key][image] = fold, cohort
        for i, (level, target) in enumerate(zip(
            ("parent", "leaf"),
            (PARENT_NOVEL if cohort == "C" else original[0], LEAF_NOVEL if cohort != "A" else original[1]),
            strict=True,
        )):
            ids = json.loads(row[f"{level}_ids"])
            probabilities = json.loads(row[f"{level}_probabilities"])
            losses[key][i].append(-log(probabilities[ids.index(target)]))
    first = truth[FINAL_SETUP]
    _require(len(first) == VAL_COUNT and len(losses) == 20 and all(first == rows for rows in truth.values()),
             "Selector candidates do not share 606 labeled proxy images")

    sfr = {}
    for level in ("parent", "child"):
        profile = f"research-{level}"
        groups = defaultdict(dict)
        for row in _csv(course_output / profile / files[profile]):
            if float(row["coverage"]) != 1.0:
                continue
            fields = SETUP if level == "child" else SETUP[:2]
            key = tuple(row[field] for field in fields)
            split = row["split"]
            _require(split not in groups[key] and not row["mask_seed"]
                     and row["split_identity"] == inputs["split_identities"][profile].get(split),
                     f"Invalid full-view research tie-break input for {key} / {split}")
            groups[key][split] = float(row[f"{level}_sfr"])
        _require(all(len(rows) == 3 for rows in groups.values()), f"Missing full-view {level} scores")
        sfr[level] = {key: mean(rows.values()) for key, rows in groups.items()}

    ranks = []
    for candidate in evidence["candidates"]:
        key = tuple(candidate[field] for field in SETUP)
        ce_parent, ce_leaf = (mean(values) for values in losses[key])
        ce_average = mean((ce_parent, ce_leaf))
        child_sfr, parent_sfr = sfr["child"][key], sfr["parent"][key[:2]]
        np.testing.assert_allclose(
            [candidate["parent_cross_entropy"], candidate["leaf_cross_entropy"],
             candidate["mean_cross_entropy"], candidate["research_child"]["mean_sfr"],
             candidate["research_parent"]["mean_sfr"]],
            [ce_parent, ce_leaf, ce_average, child_sfr, parent_sfr],
            rtol=0, atol=1e-12,
        )
        ranks.append((ce_average, child_sfr, parent_sfr, key))
    _require(len(ranks) == 20 and {rank[-1] for rank in ranks} == losses.keys()
             and ranks == sorted(ranks) and ranks[0][-1] == FINAL_SETUP
             and choice == evidence["candidates"][0], "Selector candidate rank is incorrect")
    print(f"Selector: {len(ranks)} labeled candidates; winning cross-entropy {ranks[0][0]:.12f}; "
          f"runner-up {ranks[1][0]:.12f}")

    pooled = _json(course_output / "competition-dev/calibrators.json")
    for level, fields in (("parent", SETUP[:2]), ("child", SETUP)):
        matches = [row["calibrator"] for row in pooled[level] if all(row[field] == choice[field] for field in fields)]
        _require(len(matches) == 1 and matches[0] == metadata["calibrators"][level]
                 and matches[0]["scale"] > 0 and matches[0]["coefficient"] > 0,
                 f"Final {level} calibrator disagrees with pooled selector evidence")


def _exports(output, ids, owners):
    plain = output / "probabilities.csv"
    packed = output / "probabilities.csv.gz"
    _require(_digest(plain) == _digest(packed, gzip.open), "Plain and gzip probability CSVs differ")
    columns = (
        (output / "predictions.csv", ("image", "superclass_index", "subclass_index")),
        (plain, ("image", "superclass_probabilities", "subclass_probabilities")),
    )
    tables = []
    for path, header in columns:
        with path.open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            _require(tuple(next(reader)) == header, f"Invalid header in {path}")
            rows = list(reader)
        _require(all(len(row) == len(header) for row in rows), f"Invalid row width in {path}")
        _require([row[0] for row in rows] == ids, f"CSV IDs or order disagree with the ZIP in {path}")
        tables.append(rows)

    hard = np.array([[int(parent), int(leaf)] for _, parent, leaf in tables[0]])
    _require(np.all((0 <= hard) & (hard <= [PARENT_NOVEL, LEAF_NOVEL])), "Invalid hard label IDs")
    known = hard[:, 1] != LEAF_NOVEL
    _require(np.all(owners[hard[known, 1]] == hard[known, 0]), "Hard labels violate the hierarchy")

    probabilities = []
    for column, width in ((1, PARENT_NOVEL + 1), (2, LEAF_NOVEL + 1)):
        vectors = [json.loads(row[column]) for row in tables[1]]
        _require(all(type(vector) is list and len(vector) == width
                     and all(type(value) in (int, float) for value in vector) for vector in vectors),
                 f"Invalid numeric probability vector, expected {width} columns")
        matrix = np.array(vectors, dtype=np.float64)
        _require(np.all(np.isfinite(matrix) & (matrix >= 0) & (matrix <= 1)),
                 f"Invalid values in {width}-column probabilities")
        np.testing.assert_allclose(matrix.sum(axis=1), 1, rtol=0, atol=1e-6)
        probabilities.append(matrix)
    parent, leaf = probabilities
    _require(np.all(leaf[:, -1] >= parent[:, -1]), "Novel leaf omitted novel parent mass")
    print(f"Archive inventory: {len(ids):,} unique sorted ZIP IDs in both CSVs; "
          f"hard rows={len(hard):,}, probability shapes={parent.shape}/{leaf.shape}; gzip matches plain")
    return hard, parent, leaf


def _novelty(score, calibrator):
    log_odds = ((score - calibrator["mean"]) / calibrator["scale"]) * calibrator["coefficient"]
    return np.exp(-np.logaddexp(0, -(log_odds + calibrator["intercept"])))


def _compose(parents, conditional, owner, scores, calibrators):
    q_parent = _novelty(scores[0], calibrators["parent"])
    q_child = _novelty(scores[1], calibrators["child"])
    known_parent = (1 - q_parent[:, None]) * parents
    known_leaf = (known_parent * (1 - q_child))[:, owner] * conditional
    novel_leaf = q_parent + np.sum(known_parent * q_child, axis=1)
    return np.column_stack((known_parent, q_parent)), np.column_stack((known_leaf, novel_leaf))


def _decode(parents, conditional, owner, scores, thresholds):
    routed = parents.argmax(axis=1)
    child = np.where(owner == routed[:, None], conditional, -np.inf).argmax(axis=1)
    parent_score, branch_scores = scores
    routed_child_score = branch_scores[np.arange(len(routed)), routed]
    accepted_parent = parent_score <= thresholds["parent"]["value"]
    accepted_child = routed_child_score <= thresholds["child"]["value"]
    hard = np.column_stack((
        np.where(accepted_parent, routed, PARENT_NOVEL),
        np.where(accepted_parent & accepted_child, child, LEAF_NOVEL),
    ))
    return hard, (parent_score, routed_child_score)


def _compare_hard(actual, expected, ids, source):
    mismatched = np.flatnonzero(np.any(actual != expected, axis=1))
    _require(not len(mismatched), f"{source}: {len(mismatched)} hard-route mismatches, first IDs "
             f"{[ids[index] for index in mismatched[:5]]}")


def _invert_exports(ids, hard, parent, leaf, owner, calibrators, thresholds):
    # Removing the calibrated novelty mass recovers the known distributions.
    # Centered log probabilities equal centered flat logits because softmax's
    # normalization is a common additive term in log space.
    known_parent = parent[:, :-1] / (1 - parent[:, -1, None])
    leaf_by_branch = np.stack([leaf[:, :-1][:, owner == p].sum(axis=1) for p in range(PARENT_NOVEL)], axis=1)
    _require(np.all(leaf_by_branch > 0) and np.all(leaf_by_branch <= parent[:, :-1]),
             "Leaf mass is invalid for its superclass branch")
    conditional = leaf[:, :-1] / leaf_by_branch[:, owner]
    known_leaf = known_parent[:, owner] * conditional
    _require(np.all(known_leaf > 0), "Cannot recover centered energy from a zero known-leaf probability")
    centered = np.log(known_leaf)
    centered -= centered.mean(axis=1, keepdims=True)
    energy = np.stack([-np.logaddexp.reduce(centered[:, owner == p], axis=1)
                       for p in range(PARENT_NOVEL)], axis=1)
    # Reproduce the archived FP32 subtraction at the parent boundary.
    scores = ((1 - known_parent.max(axis=1).astype(np.float32)).astype(np.float64), energy)
    replayed, routed_scores = _decode(known_parent, conditional, owner, scores, thresholds)
    _compare_hard(replayed, hard, ids, "Probability inversion")
    reconstructed = _compose(known_parent, conditional, owner, scores, calibrators)
    for actual, expected in zip(reconstructed, (parent, leaf), strict=True):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    estimated_q_child = 1 - leaf_by_branch / parent[:, :-1]
    q_child = _novelty(energy, calibrators["child"])
    np.testing.assert_allclose(estimated_q_child, q_child, rtol=0, atol=1e-6)
    print(f"Saved posterior inversion: {len(hard):,} hard routes and {q_child.size:,} branch novelty "
          f"probabilities agree; max branch drift {np.max(np.abs(q_child - estimated_q_child)):.3g}")
    return routed_scores


def _checkpoint(output, metadata, owner):
    path = output / "checkpoint.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _require((checkpoint["backbone"], checkpoint["classifier"], checkpoint["split_identity"])
             == (*FINAL_SETUP[:2], metadata["split_identity"])
             and checkpoint["parent_ids"] == tuple(range(PARENT_NOVEL))
             and checkpoint["leaf_ids"] == tuple(range(LEAF_NOVEL))
             and checkpoint["parent_by_child"] == tuple(owner)
             and checkpoint["input_dim"] == 768,
             "Final checkpoint architecture or layout disagrees with the archived model")
    state = checkpoint["state_dict"]
    _require(state.keys() == {"leaf_head.weight", "leaf_head.bias"}, "Unexpected flat checkpoint parameters")
    weight, bias = state["leaf_head.weight"], state["leaf_head.bias"]
    for value, shape in ((weight, (LEAF_NOVEL, 768)), (bias, (LEAF_NOVEL,))):
        _require(value.shape == shape and value.dtype == torch.float32 and torch.isfinite(value).all(),
                 "Invalid flat checkpoint parameter tensor")
    print(f"Final checkpoint SHA-256 {_digest(path)}")
    return weight, bias


@torch.inference_mode()
def _head(embeddings, state, owner):
    logits = F.linear(embeddings, *(value.to(embeddings.device) for value in state))
    leaf = logits.softmax(dim=1)
    centered = logits - logits.mean(dim=1, keepdim=True)
    branches = [np.flatnonzero(owner == p).tolist() for p in range(PARENT_NOVEL)]
    parent = torch.stack([leaf[:, branch].sum(dim=1) for branch in branches], dim=1)
    conditional = torch.empty_like(leaf)
    for branch in branches:
        conditional[:, branch] = logits[:, branch].softmax(dim=1)
    energy = torch.stack([-centered[:, branch].logsumexp(dim=1) for branch in branches], dim=1)
    scores = (1 - parent.max(dim=1).values, energy)
    return (
        parent.cpu().numpy().astype(np.float64),
        conditional.cpu().numpy().astype(np.float64),
        tuple(value.cpu().numpy().astype(np.float64) for value in scores),
    )


def _check_gates(scores, thresholds, source):
    for level, values, atol in zip(("parent", "child"), scores, (PARENT_GATE_ATOL, CHILD_GATE_ATOL), strict=True):
        threshold = thresholds[level]
        n = len(values)
        index = ceil(0.95 * n) - 1
        cutoff = np.partition(values, index)[index]
        replayed_accept = np.count_nonzero(values <= cutoff)
        archived_accept = np.count_nonzero(values <= threshold["value"])
        ties = np.count_nonzero(values == cutoff)
        distance = abs(cutoff - threshold["value"])
        print(f"{source} {level} gate: refit {replayed_accept}/{n} accepted, "
              f"stored cutoff {archived_accept}/{n} accepted; "
              f"cutoff {cutoff:.10g} vs {threshold['value']:.10g}, drift {distance:.3g}, ties {ties}")
        _require(n == threshold["support"] == VAL_COUNT
                 and replayed_accept / n == threshold["validation_acceptance"] and distance <= atol,
                 f"{source} {level} gate did not reproduce archived validation quantile")


def _cached_val(output, metadata, val_ids, state, owner, thresholds):
    index = output / "verification/feature-index.json"
    if not index.exists():
        print("Known-validation feature cache unavailable")
        return
    entry = _json(index)["known_val"]
    cache = output / entry["path"]
    if not cache.exists():
        print("Known-validation feature cache unavailable")
        return
    _require(_digest(cache) == entry["sha256"], "Known-validation feature cache hash disagrees")
    features = torch.load(cache, map_location="cpu", weights_only=True)
    embeddings = features["embeddings"]
    _require(features["image_ids"] == tuple(("train", name) for name in val_ids)
             and embeddings.shape == (metadata["known_val_images"], 768)
             and embeddings.dtype == torch.float32 and torch.isfinite(embeddings).all(),
             "Known-validation feature cache IDs or embeddings disagree with the manifest")
    parents, conditional, scores = _head(embeddings, state, owner)
    _, routed_scores = _decode(parents, conditional, owner, scores, thresholds)
    _check_gates(routed_scores, thresholds, "Cached known-validation CPU")


def _raw_embeddings(path, members, ids, model, preset, device, batch_size):
    from PIL import Image
    from torchvision.transforms import Normalize, ToTensor

    tensor = ToTensor()
    normalize = Normalize(preset.mean, preset.std)
    batches = []
    with ZipFile(path) as archive, torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            pixels = []
            for filename in ids[start:start + batch_size]:
                with archive.open(members[filename]) as stream, Image.open(stream) as jpeg:
                    pixels.append(tensor(jpeg.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC)))
            batch = normalize(torch.stack(pixels).to(device))
            batches.append(model(batch).cpu())
    return torch.cat(batches).to(device)


def _raw_replay(data, metadata, val_members, val_ids, test_members, test_ids, state,
                owners, thresholds, hard, parent, leaf, saved_scores, device):
    from torchvision.models import ViT_B_16_Weights, vit_b_16

    model_weights = ViT_B_16_Weights.IMAGENET1K_V1
    model = vit_b_16(weights=model_weights)
    cache_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(model_weights.url).name
    _require(_digest(cache_path) == "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9",
             "ViT pretrained weights do not match the pinned course backbone weights")
    model.heads = torch.nn.Identity()
    model = model.to(device).requires_grad_(False).eval()
    torch.set_float32_matmul_precision("highest")
    batch_size = metadata["feature_batch_size"]
    preset = model_weights.transforms()

    print(f"Raw JPEG replay on {device}: {len(val_ids):,} known-validation and {len(test_ids):,} test images",
          flush=True)
    val = _raw_embeddings(data / "train_images.zip", val_members, val_ids, model, preset, device, batch_size)
    val_parents, val_conditional, val_scores = _head(val, state, owners)
    _, routed_val_scores = _decode(val_parents, val_conditional, owners, val_scores, thresholds)
    _check_gates(routed_val_scores, thresholds, "Raw known-validation")

    test = _raw_embeddings(data / "test_images.zip", test_members, test_ids, model, preset, device, batch_size)
    test_parents, test_conditional, test_scores = _head(test, state, owners)
    actual_hard, routed_test_scores = _decode(test_parents, test_conditional, owners, test_scores, thresholds)
    replayed = _compose(test_parents, test_conditional, owners, test_scores, metadata["calibrators"])
    for level, scores, saved, atol in zip(("parent", "child"), routed_test_scores, saved_scores,
                                          (PARENT_GATE_ATOL, CHILD_GATE_ATOL), strict=True):
        distances = np.abs(scores - thresholds[level]["value"])
        drift = np.abs(scores - saved)
        print(f"Raw test {level} gate: {np.count_nonzero(distances == 0)} exact cutoff ties; "
              f"{np.count_nonzero(distances <= atol)} rows within {atol:g}; closest {distances.min():.3g}; "
              f"max absolute score drift vs inverted export {drift.max():.3g}")
        np.testing.assert_allclose(scores, saved, rtol=0, atol=atol)
    print(f"Raw test hard routes: {np.count_nonzero(np.all(actual_hard == hard, axis=1)):,}/{len(hard):,} exact")
    _compare_hard(actual_hard, hard, test_ids, "Raw JPEG inference")
    for level, actual, expected in zip(("parent", "leaf"), replayed, (parent, leaf), strict=True):
        delta = np.abs(actual - expected)
        print(f"Raw test {level} posterior: max absolute drift {delta.max():.8g}, "
              f"mean {delta.mean():.3g}, tolerance {RAW_PROB_ATOL:g}")
        np.testing.assert_allclose(actual, expected, rtol=0, atol=RAW_PROB_ATOL)


def _audit(root, raw_device):
    data = root / "data"
    course_output = root / "results/course"
    output = course_output / "competition"
    metadata = _json(output / "run_metadata.json")
    _require(metadata["profile"] == "competition" and metadata["coverage"] == 1
             and metadata["mask_seed"] is None and metadata["probabilities_available"]
             and metadata["hard_decoder"] == "parent-first"
             and metadata["test_images"] == TEST_COUNT,
             "Run metadata does not describe the final full-view dual export")
    train_members, train_digest = _inventory(data / "train_images.zip")
    test_members, test_digest = _inventory(data / "test_images.zip")
    _require(metadata["dataset_revision"] == f"course-train:{train_digest}"
             and metadata["test_revision"] == f"course-test:{test_digest}"
             and len(test_members) == TEST_COUNT, "Run metadata does not match the raw ZIP bytes and inventory")
    train, owners = _training(data, train_members)
    test_ids = sorted(test_members)
    seed, val_ids = _manifest(output, metadata, test_ids, train)
    _selector(course_output, metadata, seed, train)
    state = _checkpoint(output, metadata, owners)
    thresholds = _json(output / "thresholds.json")
    for level in ("parent", "child"):
        gate = thresholds[level]
        _require(gate["support"] == VAL_COUNT and np.isfinite(gate["value"])
                 and ceil(0.95 * VAL_COUNT) / VAL_COUNT <= gate["validation_acceptance"] <= 1,
                 f"Invalid archived {level} gate")
    hard, parent, leaf = _exports(output, test_ids, owners)
    saved_scores = _invert_exports(test_ids, hard, parent, leaf, owners, metadata["calibrators"], thresholds)
    if raw_device:
        _raw_replay(data, metadata, train_members, val_ids, test_members, test_ids,
                    state, owners, thresholds, hard, parent, leaf, saved_scores, raw_device)
    else:
        _cached_val(output, metadata, val_ids, state, owners, thresholds)


def audit_archive(root: Path) -> None:
    """Verify both exported files, provenance, and known-validation cache if present."""
    _audit(root, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--raw-device", help="Recompute all JPEG embeddings on this torch device")
    args = parser.parse_args()
    _audit(args.root, args.raw_device)


if __name__ == "__main__":
    main()
