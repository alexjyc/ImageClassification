"""Independent replay of the saved course smoke and labeled research experiments."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import groupby, product
from math import isclose, isfinite
from pathlib import Path
from random import Random
from statistics import median
from zipfile import ZipFile
import csv
import gzip
import json

import torch
import yaml


VIT = "torchvision:vit_b_16:IMAGENET1K_V1"
CLIP = "open_clip:ViT-B-16:openai:quick-gelu"
SETUPS = tuple(product((VIT, CLIP), ("flat", "hierarchical"))) + ((CLIP, "clip-zero-shot"),)
NORMS = {
    VIT: ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    CLIP: ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}
DIMENSIONS = {VIT: 768, CLIP: 512}
SCORE_SCOPES = tuple(product(("msp", "energy"), ("global", "within-parent")))
SEEDS = (11, 22, 33)
FULL = ("1.0", "")
PARTIAL = tuple(product(("0.25", "0.5"), map(str, SEEDS)))
SMOKE = (FULL, ("0.5", "11"))
KEY_FIELDS = ("split", "split_identity", "backbone", "classifier", "coverage", "mask_seed", "score", "scope")
RAW_FIELDS = KEY_FIELDS + (
    "role", "image_partition", "image_filename", "cohort", "true_parent_id", "true_leaf_id",
    "parent_score", "routed_parent_id", "predicted_parent_id",
)
CHILD_FIELDS = ("child_score", "routed_leaf_id", "predicted_leaf_id")
PAIR_FIELDS = ("child_sfr", "child_validation_acceptance", "child_auroc")
NOVEL_PARENT = 3
NOVEL_LEAF = 87
MSP_ROUNDING = 4 * torch.finfo(torch.float32).eps


def check(condition, detail):
    if not condition:
        raise ValueError(f"Research audit: {detail}")


def canonical_digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def row_key(row, fields=KEY_FIELDS):
    return tuple(row[field] for field in fields)


def compare_rows(path, expected, key_fields=KEY_FIELDS):
    remaining = dict(expected)
    for row in read_csv(path):
        key = row_key(row, key_fields)
        check(key in remaining, f"{path}: unexpected or duplicate condition {key}")
        calculated = remaining.pop(key)
        observed = {field: value for field, value in row.items() if field not in key_fields}
        check(observed.keys() == calculated.keys(), f"{path}: wrong columns for {key}")
        for field, value in calculated.items():
            actual = observed[field]
            if isinstance(value, float):
                match = bool(actual) and isclose(float(actual), value, rel_tol=1e-11, abs_tol=1e-12)
            else:
                match = actual == ("" if value is None else str(value))
            check(match, f"{path}: {key} {field} is {actual!r}, expected {value!r}")
    check(not remaining, f"{path}: missing {len(remaining)} conditions")


def rate(values):
    return sum(values) / len(values) if values else None


def auc(scores, positives):
    """Mann–Whitney AUROC, with half credit for ties."""
    positive_count = sum(positives)
    negative_count = len(positives) - positive_count
    if not positive_count or not negative_count:
        return None
    lower_negatives = doubled_pairs = 0
    for _, tied in groupby(sorted(zip(scores, positives)), key=lambda value: value[0]):
        observed = [positive for _, positive in tied]
        tied_positives = sum(observed)
        tied_negatives = len(observed) - tied_positives
        doubled_pairs += tied_positives * (2 * lower_negatives + tied_negatives)
        lower_negatives += tied_negatives
    return doubled_pairs / (2 * positive_count * negative_count)


def quantile(values):
    # ceil(0.95 * n), expressed as an exact integer order statistic.
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]


def release_inputs(data):
    labels = {}
    children = {}
    by_child = defaultdict(list)
    for row in read_csv(data / "train_data.csv"):
        filename, parent, child = row["image"], int(row["superclass_index"]), int(row["subclass_index"])
        check(filename not in labels, f"duplicate release row {filename}")
        check(children.setdefault(child, parent) == parent, f"inconsistent parent for leaf {child}")
        labels[filename] = parent, child
        by_child[child].append(filename)

    for csv_name, expected in (
        ("superclass_mapping.csv", set(children.values()) | {NOVEL_PARENT}),
        ("subclass_mapping.csv", set(children) | {NOVEL_LEAF}),
    ):
        label_ids = [int(row["index"]) for row in read_csv(data / csv_name)]
        check(len(label_ids) == len(expected) and set(label_ids) == expected, f"{csv_name}: label coverage")

    with ZipFile(data / "train_images.zip") as archive:
        jpeg_hashes = {
            filename: sha256(archive.read(f"train_images/{filename}")).digest() for filename in labels
        }
    return labels, children, by_child, jpeg_hashes


def expected_manifest(profile, index, labels, children, by_child, smoke):
    parents = tuple(sorted(set(children.values()) - ({index} if profile == "research-parent" else set())))
    held_out = set()
    for parent in parents:
        ordered = sorted(
            (child for child, owner in children.items() if owner == parent),
            key=lambda child: sha256(f"4776:{parent}:{child}".encode()).digest(),
        )
        start = 2 * index if profile == "research-child" else 0
        held_out.update(ordered[start:start + 2])
    retained = tuple(sorted(child for child, parent in children.items() if parent in parents and child not in held_out))
    assignments = {}
    for child, filenames in by_child.items():
        if child in retained:
            ordered = sorted(filenames, key=lambda name: sha256(f"4776:course:train:{name}".encode()).digest())
            one_tenth = len(ordered) // 10
            for ranks, assignment in (
                (ordered[:one_tenth], ("known_val", None)),
                (ordered[one_tenth:2 * one_tenth], ("eval", "A")),
                (ordered[2 * one_tenth:], ("fit", None)),
            ):
                assignments.update(dict.fromkeys(ranks, assignment))
        else:
            cohort = "B" if children[child] in parents else "C"
            assignments.update(dict.fromkeys(filenames, ("eval", cohort)))

    selected = []
    count = Counter()
    for filename, (parent, child) in sorted(labels.items()):
        role, cohort = assignments[filename]
        count[role, child] += 1
        if not smoke or count[role, child] <= 2:
            selected.append({
                "image_id": ["train", filename], "superclass_index": parent,
                "subclass_index": child, "role": role, "cohort": cohort,
            })
    return {
        "profile": profile, "split_index": index, "split_seed": 4776,
        "known_superclass_ids": list(parents), "known_subclass_ids": list(retained), "rows": selected,
    }


def validate_manifest(directory, profile, index, release, smoke=False):
    labels, children, by_child, jpeg_hashes = release
    metadata = read_json(directory / "run_metadata.json")
    expected = expected_manifest(profile, index, labels, children, by_child, smoke=smoke)
    identity = canonical_digest(expected)
    name = f"{profile}-{index}"
    manifest_ref = Path("manifests") / f"{name}-{identity}.json"
    check(metadata["manifest"] == manifest_ref.as_posix(), f"{directory}: portable manifest reference")
    check(read_json(directory / manifest_ref) == {**expected, "identity": identity},
          f"{directory}: manifest disagrees with the independently reconstructed release split")
    source_identity = canonical_digest(expected_manifest(profile, index, labels, children, by_child, smoke=False))
    check(metadata["source_split_identity"] == source_identity, f"{directory}: source split identity")
    filenames = [row["image_id"][1] for row in expected["rows"]]
    image_digest = sha256(b"".join(jpeg_hashes[filename] for filename in filenames)).hexdigest()
    check(metadata["dataset_revision"] == f"course-train:{image_digest}", f"{directory}: release JPEG revision")
    check(metadata["split_identity"] == identity and metadata["split"] == name, f"{directory}: manifest identity")
    roles = Counter(row["role"] for row in expected["rows"])
    for role in ("fit", "known_val", "eval"):
        check(roles[role] == metadata[f"{role}_images"], f"{directory}: incorrect {role} support")
    return expected, metadata


def verify_runtime(directory, metadata, conditions, smoke=False):
    expected = [{"coverage": float(coverage), "mask_seed": int(seed) if seed else None}
                for coverage, seed in conditions]
    config = yaml.safe_load((directory / "resolved_config.yaml").read_text(encoding="utf-8"))
    check(metadata["conditions"] == expected, f"{directory}: metadata conditions")
    for key, value in {
        "profile": metadata["profile"], "device": "cuda", "head_seed": 4777,
        "split_seed": 4776, "mask_seeds": [11] if smoke else list(SEEDS), "feature_batch_size": 16,
        "checkpoints": {"supervised_vit": "IMAGENET1K_V1", "clip_model": "ViT-B-16", "clip_pretrained": "openai"},
        "prompt_template": "a photo of a {label}",
    }.items():
        check(config[key] == value, f"{directory}: resolved configuration {key}")
    for key, value in {
        "device": "cuda", "device_name": "Tesla T4", "feature_batch_size": 16,
        "head_batch_size": 256, "head_epochs": 2 if smoke else 20, "head_seed": 4777,
        "torchvision_version": "0.24.1", "open_clip_torch_version": "3.2.0",
    }.items():
        check(metadata[key] == value, f"{directory}: runtime metadata {key}")
    check(metadata["driver"] and metadata["cuda_runtime"] and metadata["runtime_seconds"] > 0,
          f"{directory}: missing runtime or driver")


def verify_checkpoints(directory, manifest, metadata, children):
    parents = tuple(manifest["known_superclass_ids"])
    leaves = tuple(manifest["known_subclass_ids"])
    dense = tuple(parents.index(children[leaf]) for leaf in leaves)
    expected_files = {f"{model.replace(':', '-')}.{kind}.pt": (model, kind) for model, kind in SETUPS}
    paths = {path.name: path for path in (directory / "checkpoints").glob("*.pt")}
    check(paths.keys() == expected_files.keys(), f"{directory}: checkpoint setup grid")
    checkpoints = {}
    for filename, (backbone, kind) in expected_files.items():
        saved = torch.load(paths[filename], weights_only=True, map_location="cpu")
        dim = DIMENSIONS[backbone]
        check((saved["backbone"], saved["classifier"], saved["input_dim"], saved["split_identity"],
               saved["parent_ids"], saved["leaf_ids"], saved["parent_by_child"]) ==
              (backbone, kind, dim, metadata["split_identity"], parents, leaves, dense),
              f"{directory}: checkpoint provenance for {filename}")
        if kind == "flat":
            shapes = {"leaf_head.weight": (len(leaves), dim), "leaf_head.bias": (len(leaves),)}
        elif kind == "hierarchical":
            shapes = {"parent_head.weight": (len(parents), dim), "parent_head.bias": (len(parents),)}
            for parent in range(len(parents)):
                shapes[f"child_heads.{parent}.weight"] = (dense.count(parent), dim)
                shapes[f"child_heads.{parent}.bias"] = (dense.count(parent),)
        else:
            shapes = {"text_embeddings": (len(leaves), dim), "scale": ()}
        state = saved["state_dict"]
        check({key: tuple(value.shape) for key, value in state.items()} == shapes
              and all(value.isfinite().all() for value in state.values()), f"{filename}: invalid state")
        if kind == "clip-zero-shot":
            check(state["scale"] > 0 and torch.allclose(state["text_embeddings"].norm(dim=1),
                  torch.ones(len(leaves)), atol=1e-6, rtol=1e-6), f"{filename}: invalid text vectors")
        checkpoints[backbone, kind] = saved
    return checkpoints


def mask_cache_keys(manifest, metadata, conditions):
    role_ids = {role: [row["image_id"] for row in manifest["rows"] if row["role"] == role]
                for role in ("fit", "known_val", "eval")}
    cache = {}
    for role, ids in role_ids.items():
        for coverage, seed in ((FULL,) if role == "fit" else conditions):
            for backbone, (mean, std) in NORMS.items():
                key = canonical_digest({
                    "dataset": metadata["dataset_revision"], "split_identity": metadata["split_identity"],
                    "role": role, "image_ids": ids, "checkpoint": backbone, "device": metadata["device"],
                    "preprocessing": ((224, 16, 0.5, "BICUBIC", "sha256-python-shuffle-v1"), mean, std),
                    "coverage": float(coverage), "mask_seed": int(seed) if seed else None,
                })
                cache[f"{key}.pt"] = ((backbone, role, coverage, seed), ids)
    return cache


def verify_mask_design(manifest):
    # One permutation is keyed by image ID and seed, shared by coverage, backbone, and head.
    for row in manifest["rows"]:
        if row["role"] == "fit":
            continue
        prefixes = set()
        for seed in SEEDS:
            payload = json.dumps((row["image_id"], seed), separators=(",", ":")).encode()
            permutation = list(range(196))
            Random(int.from_bytes(sha256(payload).digest(), "big")).shuffle(permutation)
            low, medium = set(permutation[:49]), set(permutation[:98])
            check(len(low) == 49 and len(medium) == 98 and low < medium,
                  f"{row['image_id']}: masks are not nested")
            prefixes.add(frozenset(low))
        check(len(prefixes) == len(SEEDS), f"{row['image_id']}: repeated masks across seeds")


def truth_index(manifest, role):
    return {
        tuple(row["image_id"]): (row["cohort"] or "", row["superclass_index"], row["subclass_index"])
        for row in manifest["rows"] if row["role"] == role
    }


def score_parts(rows, manifest, children, condition, smoke=False):
    parent_only = manifest["profile"] == "research-parent"
    valid_parents = set(manifest["known_superclass_ids"])
    valid_children = set(manifest["known_subclass_ids"])
    truth = {role: truth_index(manifest, role) for role in (("eval",) if smoke else ("eval", "known_val"))}
    output = {role: {} for role in truth}
    for row in rows:
        role = row.get("role", "eval")
        image = row["image_partition"], row["image_filename"]
        check(role in truth and image in truth[role] and image not in output[role],
              f"{condition}: invalid or repeated {role} row {image}")
        official = row["cohort"], int(row["true_parent_id"]), int(row["true_leaf_id"])
        check(official == truth[role][image], f"{condition}: score truth mismatch for {image}")
        parent = float(row["parent_score"])
        child = None if parent_only else float(row["child_score"])
        check(isfinite(parent) and -MSP_ROUNDING <= parent <= 1 and (child is None or isfinite(child)),
              f"{condition}: invalid scores for {image}")
        if child is not None and condition[-2] == "msp":
            check(-MSP_ROUNDING <= child <= 1, f"{condition}: MSP outside its bounds for {image}")
        route_parent = int(row["routed_parent_id"])
        route_child = None if parent_only else int(row["routed_leaf_id"])
        check(route_parent in valid_parents and (route_child is None or
              (route_child in valid_children and children[route_child] == route_parent)),
              f"{condition}: invalid hierarchical route for {image}")
        predicted_parent = row["predicted_parent_id"]
        predicted_child = None if parent_only else row["predicted_leaf_id"]
        if role == "known_val":
            check(predicted_parent == "" and predicted_child in (None, ""),
                  f"{condition}: validation row contains an evaluation prediction")
        output[role][image] = (official, parent, child, route_parent, route_child, predicted_parent, predicted_child)
    check(all(output[role].keys() == truth[role].keys() for role in truth),
          f"{condition}: score membership differs from manifest")
    return output


def metrics(evaluation, validation, condition, parent_only, cutoffs=None):
    scores = [*zip(*validation, strict=True)]
    cutoffs = tuple(quantile(values) for values in scores) if cutoffs is None else cutoffs
    parent_gate, child_gate = (cutoffs[0], None if parent_only else cutoffs[1])
    parent_rates = defaultdict(list)
    child_correct, child_b, joint_a, child_auc_pairs, parent_auc_pairs = [], [], [], [], []
    supports = dict.fromkeys("ABC", 0)
    rejected_parent = rejected_child = 0
    for image, (truth, pscore, cscore, parent, child, predicted_p, predicted_c) in evaluation.items():
        cohort, true_parent, true_child = truth
        supports[cohort] += 1
        accept_p = pscore <= parent_gate
        check(int(predicted_p) == (parent if accept_p else NOVEL_PARENT),
              f"{condition}: incorrect parent gate or decoding for {image}")
        rejected_parent += not accept_p
        parent_rates[cohort].append(accept_p if cohort == "C" else parent == true_parent)
        parent_auc_pairs.append((pscore, cohort == "C"))
        if not parent_only:
            accept_c = cscore <= child_gate
            check(int(predicted_c) == (child if accept_p and accept_c else NOVEL_LEAF),
                  f"{condition}: incorrect parent-first leaf decoding for {image}")
            rejected_child += not (accept_p and accept_c)
            if cohort == "A":
                child_correct.append(child == true_child)
                joint_a.append(accept_p and accept_c)
            if cohort == "B":
                child_b.append(accept_c)
            if cohort in "AB":
                child_auc_pairs.append((cscore, cohort == "B"))

    summary = {
        "parent_threshold": parent_gate,
        "parent_validation_support": len(validation),
        "parent_validation_acceptance": rate([value <= parent_gate for value in scores[0]]),
        **{f"support_{cohort.lower()}": count for cohort, count in supports.items()},
        "parent_sfr": rate(parent_rates["C"]),
        "parent_auroc": auc(*zip(*parent_auc_pairs, strict=True)),
        "parent_accuracy_a": rate(parent_rates["A"]),
        "parent_accuracy_b": rate(parent_rates["B"]),
        "predicted_novel_parent": rejected_parent,
    }
    if parent_only:
        summary["held_out_parent_id"] = int(condition[0].rsplit("-", 1)[1])
    else:
        summary.update({
            "child_threshold": child_gate,
            "child_validation_support": len(validation),
            "child_validation_acceptance": rate([value <= child_gate for value in scores[1]]),
            "child_sfr": rate(child_b),
            "child_auroc": auc(*zip(*child_auc_pairs, strict=True)),
            "routed_child_accuracy_a": rate(child_correct),
            "joint_known_acceptance": rate(joint_a),
            "predicted_novel_leaf": rejected_child,
        })
    return summary


def audit_profile(root, profile, release):
    directory = root / profile
    parent_only = profile == "research-parent"
    conditions = (FULL,) if parent_only else (*PARTIAL, FULL)
    all_results, identities = {}, {}
    evaluation_count = validation_count = 0
    negative_parent_msp = []
    feature_index = read_json(directory / "verification/feature-index.json") if parent_only else None
    revisions = set()
    for index in range(3):
        split = f"{profile}-{index}"
        split_dir = directory / split
        manifest, metadata = validate_manifest(split_dir, profile, index, release)
        identity = metadata["split_identity"]
        portable_manifest = root / metadata["manifest"]
        check(read_json(portable_manifest) == {**manifest, "identity": identity},
              f"{portable_manifest}: canonical copy mismatch")
        identities[split] = identity
        revisions.add(metadata["dataset_revision"])
        verify_runtime(split_dir, metadata, conditions)
        verify_checkpoints(split_dir, manifest, metadata, release[1])
        if parent_only:
            cache = mask_cache_keys(manifest, metadata, conditions)
            listed = {item["name"]: item for item in feature_index[split]}
            check(len(cache) == len(feature_index[split]) and listed.keys() == cache.keys(),
                  f"{split}: feature cache coverage")
            for name, ((backbone, _, _, _), ids) in cache.items():
                item = listed[name]
                check(item["image_ids"] == ids and item["finite"] is True
                      and item["embedding_shape"] == [len(ids), DIMENSIONS[backbone]], f"{split}: {name} feature provenance")
        else:
            verify_mask_design(manifest)

        expected_keys = {
            (split, identity, *setup, *view, *score)
            for setup, view, score in product(SETUPS, conditions, SCORE_SCOPES[:1] if parent_only else SCORE_SCOPES)
        }
        result = {}
        routes_by_view = {}
        with gzip.open(split_dir / "scores.csv.gz", "rt", encoding="utf-8", newline="") as stream:
            rows = csv.DictReader(stream)
            fields = RAW_FIELDS + (() if parent_only else CHILD_FIELDS)
            check(len(rows.fieldnames) == len(fields) and set(rows.fieldnames) == set(fields), f"{split}: raw CSV schema")
            for key, partition in groupby(rows, key=row_key):
                check(key in expected_keys and key not in result, f"{split}: unexpected or duplicate score condition {key}")
                scored = score_parts(partition, manifest, release[1], key)
                validation = [row[1:2] if parent_only else row[1:3] for row in scored["known_val"].values()]
                result[key] = metrics(scored["eval"], validation, key, parent_only)
                for role, records in scored.items():
                    negative_parent_msp.extend(
                        (key[0], key[3], role, image[1], row[1])
                        for image, row in records.items() if row[1] < 0
                    )
                routes = {role: {image: row[1:2] + row[3:5] for image, row in records.items()}
                          for role, records in scored.items()}
                check(routes == routes_by_view.setdefault(key[:-2], routes),
                      f"{key}: parent score or routing differs between scores/scopes")
                evaluation_count += len(scored["eval"])
                validation_count += len(validation)
        check(result.keys() == expected_keys and len(result) == metadata["result_rows"], f"{split}: incomplete condition grid")
        check(metadata["prediction_rows"] == len(result) * metadata["eval_images"]
              and metadata["validation_score_rows"] == len(result) * metadata["known_val_images"],
              f"{split}: raw score totals")
        compare_rows(split_dir / "results.csv", result)
        all_results.update(result)

    aggregate = read_json(directory / "run_metadata.json")
    verify_runtime(directory, aggregate, conditions)
    check(aggregate["split_identities"] == identities and aggregate["result_rows"] == len(all_results)
          and revisions == {aggregate["dataset_revision"]}
          and aggregate["mask_seeds"] == ([] if parent_only else list(SEEDS)), f"{profile}: aggregate metadata")
    compare_rows(directory / "results.csv", all_results)
    counts = (len(all_results), evaluation_count, validation_count)
    check(counts == ((15, 42020, 5580) if parent_only else (420, 418740, 237020)),
          f"{profile}: artifact totals {counts}")
    print(f"{profile}: {counts[0]:,} summaries from {counts[1]:,} evaluation and {counts[2]:,} validation score rows")
    if negative_parent_msp:
        print(f"{profile}: near-zero negative parent MSP values from float32 rounding {negative_parent_msp}")
    return all_results


def replay_checkpoint(checkpoint, embeddings):
    """Compute the exported gates from the inference equations, using no production code."""
    functional = torch.nn.functional
    kind = checkpoint["classifier"]
    state = {name: value.to(embeddings.dtype) for name, value in checkpoint["state_dict"].items()}
    parent_by_child = torch.tensor(checkpoint["parent_by_child"])
    branches = [(parent_by_child == parent).nonzero().flatten() for parent in range(len(checkpoint["parent_ids"]))]
    if kind == "hierarchical":
        parent_logits = functional.linear(embeddings, state["parent_head.weight"], state["parent_head.bias"])
        parent_prob = torch.softmax(parent_logits, dim=1)
        probability = embeddings.new_empty((len(embeddings), len(parent_by_child)))
        energy = torch.empty_like(probability)
        centered_parent = parent_logits - parent_logits.mean(dim=1, keepdim=True)
        for parent, branch in enumerate(branches):
            prefix = f"child_heads.{parent}"
            child_logits = functional.linear(embeddings, state[f"{prefix}.weight"], state[f"{prefix}.bias"])
            probability[:, branch] = torch.softmax(child_logits, dim=1)
            energy[:, branch] = centered_parent[:, parent, None] + child_logits - child_logits.mean(dim=1, keepdim=True)
        joint = probability * parent_prob[:, parent_by_child]
    else:
        if kind == "clip-zero-shot":
            logits = state["scale"] * (functional.normalize(embeddings) @ state["text_embeddings"].T)
            energy = logits
        else:
            logits = functional.linear(embeddings, state["leaf_head.weight"], state["leaf_head.bias"])
            energy = logits - logits.mean(dim=1, keepdim=True)
        joint = torch.softmax(logits, dim=1)
        probability = torch.empty_like(joint)
        for branch in branches:
            probability[:, branch] = torch.softmax(logits[:, branch], dim=1)
        parent_prob = torch.stack([joint[:, branch].sum(dim=1) for branch in branches], dim=1)

    parent_confidence, route = parent_prob.max(dim=1)
    admissible = parent_by_child[None, :] == route[:, None]
    conditional = probability.masked_fill(~admissible, -torch.inf)
    route_leaf = torch.tensor(checkpoint["leaf_ids"])[conditional.argmax(dim=1)]
    route_parent = torch.tensor(checkpoint["parent_ids"])[route]
    scores = {
        ("msp", "global"): 1 - joint.max(dim=1).values,
        ("msp", "within-parent"): 1 - conditional.max(dim=1).values,
        ("energy", "global"): -torch.logsumexp(energy, dim=1),
        ("energy", "within-parent"): -torch.logsumexp(energy.masked_fill(~admissible, -torch.inf), dim=1),
    }
    return 1 - parent_confidence, route_parent, route_leaf, scores


def verify_smoke_fit(manifest, checkpoints, embeddings):
    """Replay the two full-view training steps from the saved fit partition."""
    nn = torch.nn
    xent = nn.functional.cross_entropy
    parents = manifest["known_superclass_ids"]
    leaves = manifest["known_subclass_ids"]
    fit = [row for row in manifest["rows"] if row["role"] == "fit"]
    parent_targets = torch.tensor([parents.index(row["superclass_index"]) for row in fit])
    leaf_targets = torch.tensor([leaves.index(row["subclass_index"]) for row in fit])
    max_error = 0.0
    for backbone, dim in DIMENSIONS.items():
        saved_flat = checkpoints[backbone, "flat"]
        saved_tree = checkpoints[backbone, "hierarchical"]
        groups = [[leaf for leaf, owner in enumerate(saved_tree["parent_by_child"]) if owner == parent]
                  for parent in range(len(parents))]
        local_positions = {leaf: index for group in groups for index, leaf in enumerate(group)}
        local_targets = torch.tensor([local_positions[leaf] for leaf in leaf_targets.tolist()])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4777)
            flat = nn.Linear(dim, len(leaves))
            parent_head = nn.Linear(dim, len(parents))
            child_heads = nn.ModuleList(nn.Linear(dim, len(group)) for group in groups)
        optimizer = torch.optim.AdamW(
            [*flat.parameters(), *parent_head.parameters(), *child_heads.parameters()],
            lr=1e-3, weight_decay=1e-4,
        )
        generator = torch.Generator().manual_seed(4777)
        full_features = embeddings[backbone, "fit", *FULL]
        for _ in range(2):
            order = torch.randperm(len(fit), generator=generator)
            x, y_parent = full_features[order], parent_targets[order]
            optimizer.zero_grad(set_to_none=True)
            child_loss = sum(
                xent(head(x[y_parent == parent]), local_targets[order][y_parent == parent], reduction="sum")
                for parent, head in enumerate(child_heads)
            )
            loss = xent(flat(x), leaf_targets[order]) + xent(parent_head(x), y_parent) + child_loss / len(fit)
            loss.backward()
            optimizer.step()
        for prefix, model, saved in (
            ("leaf_head", flat, saved_flat),
            ("parent_head", parent_head, saved_tree),
            *((f"child_heads.{parent}", head, saved_tree) for parent, head in enumerate(child_heads)),
        ):
            for name, value in model.state_dict().items():
                reference = saved["state_dict"][f"{prefix}.{name}"]
                errors = (reference - value).abs()
                largest = errors.max().item()
                max_error = max(max_error, largest)
                # CPU and CUDA reductions differ most on a few nearly cancelling gradients.
                check(largest <= 5e-6 and errors.mean() <= 1e-8,
                      f"{backbone}: smoke fit replay differs for {prefix}.{name}")
    return max_error


def verify_smoke_telemetry(directory, manifest, metadata, cache_count):
    verification = directory / "verification"
    cold, warm = [read_json(verification / f"{pass_name}.json") for pass_name in ("cold", "warm")]
    check(metadata == warm, f"{directory}: warm run metadata")
    check(round(cold["runtime_seconds"], 1) == 36.7 and round(warm["runtime_seconds"], 1) == 8.2,
          f"{directory}: smoke timing claims")
    check([item["checkpoint"] for item in cold["backbones"]] == [VIT, CLIP]
          and [item["checkpoint"] for item in warm["backbones"]] == [VIT, CLIP],
          f"{directory}: smoke backbone metadata")
    cold_decodes = len(manifest["rows"]) + metadata["known_val_images"] + metadata["eval_images"]
    for run, expected in ((cold, cold_decodes), (warm, 0)):
        for item in run["backbones"]:
            check(item["decoded_images"] == expected
                  and 0 < item["peak_cuda_allocated_bytes"] <= item["peak_cuda_reserved_bytes"],
                  f"{directory}: smoke cache/memory telemetry")
    hash_lists = [(verification / f"{name}.sha256").read_text() for name in ("cold", "warm")]
    check(hash_lists[0] == hash_lists[1], f"{directory}: cold versus warm digests")
    files = {"results.csv", "predictions.csv", metadata["manifest"]}
    for entry in hash_lists[0].splitlines():
        checksum, relative = entry.split(maxsplit=1)
        check(relative in files, f"{directory}: unexpected smoke digest file {relative}")
        check(sha256((directory / relative).read_bytes()).hexdigest() == checksum,
              f"{directory}: smoke artifact digest mismatch for {relative}")
        files.remove(relative)
    check(not files, f"{directory}: incomplete smoke artifact digests")
    times = [(verification / f"{name}-features.mtime").read_text() for name in ("cold", "warm")]
    check(times[0] == times[1] and len(times[0].splitlines()) == cache_count,
          f"{directory}: smoke cache timestamps")


def audit_smoke(root, release):
    directory = root / "smoke/research-child-0"
    manifest, metadata = validate_manifest(directory, "research-child", 0, release, smoke=True)
    verify_runtime(directory, metadata, SMOKE, smoke=True)
    checkpoints = verify_checkpoints(directory, manifest, metadata, release[1])
    cache = mask_cache_keys(manifest, metadata, SMOKE)
    paths = {path.name: path for path in (directory / "features").glob("*.pt")}
    check(paths.keys() == cache.keys() and len(paths) == 10, f"{directory}: smoke cache filenames")
    embeddings = {}
    for filename, (condition, ids) in cache.items():
        saved = torch.load(paths[filename], weights_only=True, map_location="cpu")
        backbone = condition[0]
        check(saved["image_ids"] == tuple(map(tuple, ids))
              and saved["embeddings"].shape == (len(ids), DIMENSIONS[backbone])
              and saved["embeddings"].isfinite().all(), f"{filename}: invalid smoke cache partition")
        embeddings[condition] = saved["embeddings"]
    fit_error = verify_smoke_fit(manifest, checkpoints, embeddings)

    groups = defaultdict(list)
    for row in read_csv(directory / "predictions.csv"):
        groups[row_key(row)].append(row)
    expected_summary = {row_key(row): row for row in read_csv(directory / "results.csv")}
    conditions = {
        (metadata["split"], metadata["split_identity"], *setup, *condition, *score)
        for setup, condition, score in product(SETUPS, SMOKE, SCORE_SCOPES)
    }
    check(groups.keys() == conditions == expected_summary.keys() and metadata["result_rows"] == len(conditions),
          f"{directory}: incomplete smoke condition grid")
    result = {}
    max_error = 0.0
    precision_replays = 0
    for setup, view in product(SETUPS, SMOKE):
        backbone, kind = setup
        validation, evaluation = [
            replay_checkpoint(checkpoints[setup], embeddings[backbone, role, *view])
            for role in ("known_val", "eval")
        ]
        ids = list(truth_index(manifest, "eval"))
        positions = {image: index for index, image in enumerate(ids)}
        for score_scope in SCORE_SCOPES:
            key = (metadata["split"], metadata["split_identity"], *setup, *view, *score_scope)
            val_scores = list(zip(validation[0].tolist(), validation[-1][score_scope].tolist(), strict=True))
            cutoffs = tuple(float(expected_summary[key][f"{level}_threshold"]) for level in ("parent", "child"))
            own_cutoffs = tuple(quantile(pair) for pair in zip(*val_scores, strict=True))
            for saved, replayed in zip(cutoffs, own_cutoffs, strict=True):
                max_error = max(max_error, abs(saved - replayed))
                check(isclose(saved, replayed, rel_tol=1e-6, abs_tol=1e-5),
                      f"{key}: smoke cutoff {saved} versus CPU {replayed}")
            stored_fields = (set(RAW_FIELDS) | set(CHILD_FIELDS)) - {"role", "routed_parent_id", "routed_leaf_id"}
            for row in groups[key]:
                check(row.keys() == stored_fields, f"{key}: incorrect smoke raw schema")
                image = row["image_partition"], row["image_filename"]
                check(image in positions, f"{key}: unknown smoke image {image}")
                position = positions[image]
                for stored, replayed in (
                    (float(row["parent_score"]), evaluation[0][position].item()),
                    (float(row["child_score"]), evaluation[-1][score_scope][position].item()),
                ):
                    max_error = max(max_error, abs(stored - replayed))
                    check(isclose(stored, replayed, rel_tol=1e-6, abs_tol=1e-5),
                          f"{key}: smoke score {stored} versus CPU {replayed} for {image}")
                row["routed_parent_id"] = evaluation[1][position].item()
                row["routed_leaf_id"] = evaluation[2][position].item()

            scored = score_parts(groups[key], manifest, release[1], key, smoke=True)
            # Use the archived evaluation scores for exact tie handling. Replay validation
            # with higher precision if float32 CPU kernels create a different cutoff tie.
            result[key] = metrics(scored["eval"], val_scores, key, False, cutoffs=cutoffs)
            for index, level in enumerate(("parent", "child")):
                field = f"{level}_validation_acceptance"
                acceptance = rate(
                    [pair[index] <= own_cutoffs[index] for pair in val_scores]
                )
                if acceptance != float(expected_summary[key][field]):
                    precise = replay_checkpoint(checkpoints[setup], embeddings[backbone, "known_val", *view].double())
                    values = (precise[0] if level == "parent" else precise[-1][score_scope]).tolist()
                    cutoff = quantile(values)
                    check(isclose(cutoff, cutoffs[index], rel_tol=1e-6, abs_tol=1e-5),
                          f"{key}: high-precision cutoff disagreement for {level}")
                    acceptance = rate([value <= cutoff for value in values])
                    precision_replays += 1
                result[key][field] = acceptance

    compare_rows(directory / "results.csv", result)
    count = sum(len(rows) for rows in groups.values())
    check(count == metadata["prediction_rows"] == 6960 and len(result) == 40
          and metadata.get("validation_score_rows", 0) == 0, f"{directory}: smoke counts")
    verify_smoke_telemetry(directory, manifest, metadata, len(cache))
    print(f"smoke: {len(result)} summaries, {count:,} predictions, {len(cache)} caches replayed on CPU "
          f"(max score difference {max_error:.3g}; {precision_replays} cutoff tie resolved with float64; "
          f"four trained heads reproduced to {fit_error:.3g})")


def pair_metrics(left, right, left_name, right_name):
    difference = {}
    for field in PAIR_FIELDS:
        difference[f"{left_name}_{field}"] = left[field]
        difference[f"{right_name}_{field}"] = right[field]
        difference[f"delta_{field}"] = right[field] - left[field]
    difference["equal_child_validation_acceptance"] = (
        left["child_validation_acceptance"] == right["child_validation_acceptance"]
    )
    return difference


def variation(numbers, scale=1):
    return f"{scale * median(numbers):+.3f} [{scale * min(numbers):+.3f}, {scale * max(numbers):+.3f}]"


def directions(pairs, field):
    values = [pair[field] for pair in pairs]
    tolerance = 1e-12 if field.endswith("auroc") else 0
    negative = sum(value < -tolerance for value in values)
    positive = sum(value > tolerance for value in values)
    return f"{negative} / {len(values) - negative - positive} / {positive}"


def audit_pairs(directory, results):
    rq1, rq2 = {}, {}
    for key, values in results.items():
        if key[4:6] != FULL:
            rq1[key] = pair_metrics(values, results[(*key[:4], *FULL, *key[-2:])], "partial", "full")
        if key[-1] == "global":
            rq2[key[:-1]] = pair_metrics(values, results[(*key[:-1], "within-parent")], "global", "within")
    check(len(rq1) == 360 and len(rq2) == 210, f"{directory}: incorrect paired grid")
    compare_rows(directory / "rq1_pairs.csv", rq1)
    compare_rows(directory / "rq2_pairs.csv", rq2, KEY_FIELDS[:-1])

    analysis = (directory / "analysis.md").read_text(encoding="utf-8")
    table = Counter()
    for line in analysis.splitlines():
        if line.startswith("| "):
            cells = tuple(cell.strip() for cell in line.split("|")[1:-1])
            if cells[0] in (VIT, CLIP, "25%", "50%", "100%") or cells[0].startswith("research-child-"):
                table[cells] += 1

    def expected_row(*cells):
        row = tuple(map(str, cells))
        check(table[row] > 0, f"analysis.md: missing or incorrect table row {row}")
        table[row] -= 1

    splits = sorted({key[0] for key in results})
    for split in splits:
        value = next(row for key, row in results.items() if key[0] == split)
        expected_row(split, *(value[field] for field in (
            "support_a", "support_b", "support_c", "child_validation_support"
        )))
    for coverage in ("0.25", "0.5", "1.0"):
        rates = [row["child_validation_acceptance"] for key, row in results.items() if key[4] == coverage]
        expected_row(f"{float(coverage):.0%}", f"{min(rates):.2%} to {max(rates):.2%}")

    groups_rise, rises_equal, groups_monotonic = 0, 0, 0
    for setup, score_scope in product(SETUPS, SCORE_SCOPES):
        group_rise, group_monotonic = 0, 0
        matching = {key: pair for key, pair in rq1.items() if key[2:4] == setup and key[-2:] == score_scope}
        for split in splits:
            group = [pair for key, pair in matching.items() if key[0] == split and key[4] == "0.25"]
            rises = all(pair["delta_child_sfr"] > 0 for pair in group)
            group_rise += rises
            rises_equal += rises and all(pair["equal_child_validation_acceptance"] for pair in group)
            group_monotonic += all(
                low["partial_child_sfr"] < middle["partial_child_sfr"] < middle["full_child_sfr"]
                for key, low in matching.items() if key[0] == split and key[4] == "0.25"
                for middle in (matching[(*key[:4], "0.5", *key[5:])],)
            )
        groups_rise += group_rise
        groups_monotonic += group_monotonic
        variations = [
            variation([pair["delta_child_sfr"] for key, pair in matching.items() if key[4] == coverage], 100)
            for coverage in ("0.25", "0.5")
        ]
        expected_row(*setup, *score_scope, f"{group_rise}/3", f"{group_monotonic}/3", *variations,
                     sum(not pair["equal_child_validation_acceptance"] for pair in matching.values()))
    for coverage in ("0.25", "0.5"):
        group = [pair for key, pair in rq1.items() if key[4] == coverage]
        expected_row(f"{float(coverage):.0%}", variation([pair["delta_child_auroc"] for pair in group]),
                     directions(group, "delta_child_auroc"))
    for setup, score in product(SETUPS, ("msp", "energy")):
        group = [pair for key, pair in rq2.items() if key[2:4] == setup and key[-1] == score]
        equal = [pair for pair in group if pair["equal_child_validation_acceptance"]]
        unequal = [pair for pair in group if not pair["equal_child_validation_acceptance"]]
        expected_row(*setup, score, directions(equal, "delta_child_sfr"), directions(unequal, "delta_child_sfr"),
                     variation([pair["delta_child_auroc"] for pair in group]))
    check(not +table, f"analysis.md: unexpected numeric rows {list(+table)}")

    group_count = len(SETUPS) * len(SCORE_SCOPES) * len(splits)
    rq2_equal = [pair for pair in rq2.values() if pair["equal_child_validation_acceptance"]]
    sfr_directions = directions(rq2_equal, "delta_child_sfr")
    auc_directions = directions(list(rq2.values()), "delta_child_auroc")
    for fragment in (
        f"Recomputed all {len(results)} result rows",
        f"Full-view SFR rose above 25% SFR at every seed for {groups_rise} of {group_count} holdout/setup/score/scope groups.",
        f"Of those, {rises_equal} had equal attained acceptance",
        f"Across {len(rq2_equal)} matched conditions with equal attained acceptance",
        f"within-parent SFR were {sfr_directions}.",
        f"There were {len(rq2) - len(rq2_equal)} matched conditions with unequal attained acceptance.",
        f"Across all {len(rq2)} conditions, the counts for lower, equal and higher within-parent AUROC were {auc_directions}.",
    ):
        check(fragment in analysis, f"analysis.md: missing claim {fragment!r}")
    print(f"subclass analysis: {len(rq1)} coverage and {len(rq2)} scope pairs; "
          f"RQ1 {groups_rise}/{group_count} rises ({groups_monotonic} monotonic); RQ2 SFR {sfr_directions}")


def audit_research(root: Path) -> None:
    release = release_inputs(root / "data")
    course = root / "results/course"
    audit_smoke(course, release)
    child = audit_profile(course, "research-child", release)
    audit_pairs(course / "research-child", child)
    audit_profile(course, "research-parent", release)


if __name__ == "__main__":
    audit_research(Path(__file__).resolve().parents[1])
