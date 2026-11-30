"""Rebuild the labeled proxy results independently from their saved evidence."""

from collections import Counter, defaultdict
import csv
import gzip
import json
from math import ceil
from pathlib import Path

import numpy as np
from scipy.special import expit, logsumexp, softmax
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
import torch


VIT = "torchvision:vit_b_16:IMAGENET1K_V1"
CLIP = "open_clip:ViT-B-16:openai:quick-gelu"
SETUPS = {(model, kind) for model in (VIT, CLIP) for kind in ("flat", "hierarchical")} | {(CLIP, "clip-zero-shot")}
VARIANTS = {(score, scope) for score in ("msp", "energy") for scope in ("global", "within-parent")}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    opener = gzip.open if path.suffix == ".gz" else Path.open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def unique_index(records, key):
    result = {key(row): row for row in records}
    require(len(result) == len(records), "Duplicate proxy artifact key")
    return result


def image_key(row):
    return int(row["fold"]), row["image_partition"], row["image_filename"]


def setup_key(row):
    return row["backbone"], row["classifier"]


def variant_key(row):
    return row["score"], row["scope"]


def predict(settings, scores):
    return expit((scores - settings["mean"]) / settings["scale"] * settings["coefficient"] + settings["intercept"])


def close(observed, expected, label, atol=2e-10):
    np.testing.assert_allclose(observed, expected, atol=atol, rtol=0, err_msg=str(label))


def probability_checks(output, raw):
    report = json.loads((output / "calibrators.json").read_text())
    settings = {key: report["logistic_settings"][key] for key in ("C", "solver", "max_iter", "tol")}
    require(settings == {"C": 1, "solver": "lbfgs", "max_iter": 1000, "tol": 1e-9}, "Unexpected logistic solver settings")
    require(report["logistic_settings"]["penalty"] == "l2" and report["logistic_settings"]["class_weight"] is None, "Unexpected regularization or weighting")
    require((report["transfer"]["proxy_known_parent_count"], report["transfer"]["final_known_parent_count"]) == (2, 3), "Missing two-to-three parent transfer note")
    groups = {}
    for gate in ("parent", "child"):
        for row in report[gate]:
            variant = ("msp", "global") if gate == "parent" else variant_key(row)
            key = (gate, *setup_key(row), *variant)
            require(key not in groups, f"Duplicate calibration group {key}")
            groups[key] = row
    expected = {("parent", *setup, "msp", "global") for setup in SETUPS} | {
        ("child", *setup, *variant) for setup in SETUPS for variant in VARIANTS
    }
    require(groups.keys() == expected, "Calibration groups do not cover the five setups and four variants")

    def gate_key(row):
        return row["gate"], *setup_key(row), *variant_key(row)

    profiles = unique_index(rows(output / "reliability.csv"), lambda row: (*gate_key(row), row["fold"]))
    posterior = unique_index(rows(output / "probabilities.csv"), lambda row: (*gate_key(row), *image_key(row)))
    raw_groups = defaultdict(list)
    for row in raw.values():
        setup, variant = setup_key(row), variant_key(row)
        if variant == ("msp", "global"):
            raw_groups["parent", *setup, *variant].append(row)
        if row["cohort"] in ("A", "B"):
            raw_groups["child", *setup, *variant].append(row)
    expected_posterior = set()
    for key, models in groups.items():
        gate = key[0]
        examples = raw_groups[key]
        raw_values = np.array([float(row[f"{gate}_score"]) for row in examples])
        is_novel = np.array([row["cohort"] == ("C" if gate == "parent" else "B") for row in examples])
        fold_ids = np.array([int(row["fold"]) for row in examples])
        require(len(examples) == (606 if gate == "parent" else 398), f"Unexpected {gate} fit pool for {key}")
        expected_posterior.update((*key, *image_key(row)) for row in examples)
        for fold in ("0", "1", "2", "pooled"):
            held = fold_ids == int(fold) if fold != "pooled" else np.zeros(len(examples), dtype=bool)
            train, targets = raw_values[~held], is_novel[~held]
            mean, scale = train.mean(), train.std() or 1.0
            model = LogisticRegression(**settings).fit(((train - mean) / scale)[:, None], targets)
            saved = models["calibrator"] if fold == "pooled" else models["held_out_calibrators"][fold]
            close([mean, scale, train.min(), train.max()], [saved[f] for f in ("mean", "scale", "score_min", "score_max")], (key, fold, "standardization/range"))
            close([model.coef_[0, 0], model.intercept_[0]], [saved["coefficient"], saved["intercept"]], (key, fold, "regression"), atol=2e-7)
            require(saved["positive_support"] == int(targets.sum()) and saved["negative_support"] == len(targets) - int(targets.sum()), f"Calibrator supports differ for {key}/{fold}")
            reliability = profiles[(*key, fold)]
            counts = (len(train), int(held.sum()), int(targets.sum()), int((~targets).sum()), int(is_novel[held].sum()), int((~is_novel[held]).sum()))
            require(counts == tuple(int(reliability[f]) for f in ("n_fit", "n_eval", "fit_positive", "fit_negative", "eval_positive", "eval_negative")), f"Reliability support differs for {key}/{fold}")
            close([train.min(), train.max()], [float(reliability[f]) for f in ("fit_score_min", "fit_score_max")], (key, fold, "fit range"))
            selected = np.arange(len(examples)) if fold == "pooled" else np.flatnonzero(held)
            q = predict(saved, raw_values[selected])
            column = "pooled_probability" if fold == "pooled" else "held_out_probability"
            for i, value in zip(selected, q, strict=True):
                artifact = posterior[(*key, *image_key(examples[i]))]
                require(int(artifact["is_novel"]) == is_novel[i] and float(artifact["raw_score"]) == raw_values[i], f"Posterior truth/raw input differs for {key}/{fold}")
                close(float(artifact[column]), value, (key, fold, column))
            if fold == "pooled":
                require(all(reliability[f] == "" for f in ("brier", "log_loss", "auroc", "eval_score_min", "eval_score_max")), f"Pooled fit has held-out metrics for {key}")
                continue
            target = is_novel[held]
            n_pos, n_neg = int(target.sum()), int((~target).sum())
            auroc = (rankdata(q)[target].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
            clipped = np.clip(q, np.finfo(float).eps, 1 - np.finfo(float).eps)
            losses = -np.where(target, np.log(clipped), np.log1p(-clipped))
            expected_metrics = [np.mean((q - target)**2), losses.mean(), auroc]
            close(expected_metrics, [float(reliability[f]) for f in ("brier", "log_loss", "auroc")], (key, fold, "held-out metrics"))
            close([raw_values[selected].min(), raw_values[selected].max()], [float(reliability[f]) for f in ("eval_score_min", "eval_score_max")], (key, fold, "evaluation range"))
    require(len(profiles) == 100 and len(posterior) == 10990 and posterior.keys() == expected_posterior, "Reliability/probability inventory differs")
    return groups, posterior


def replay_distribution(embeddings, checkpoint, parent_index):
    state = {name: tensor.numpy() for name, tensor in checkpoint["state_dict"].items()}

    def linear(prefix):
        return embeddings @ state[f"{prefix}.weight"].T + state[f"{prefix}.bias"]

    kind = checkpoint["classifier"]
    branches = [np.flatnonzero(parent_index == p) for p in range(2)]
    if kind == "hierarchical":
        parent_logits = linear("parent_head")
        parents = softmax(parent_logits, axis=1)
        known = np.empty((len(embeddings), len(parent_index)), np.float32)
        energy = np.empty_like(known)
        for p, branch in enumerate(branches):
            block = linear(f"child_heads.{p}")
            known[:, branch] = softmax(block, axis=1) * parents[:, p, None]
            energy[:, branch] = block - block.mean(axis=1, keepdims=True) + (parent_logits[:, p] - parent_logits.mean(axis=1))[:, None]
        conditional = np.empty_like(known)
        for p, branch in enumerate(branches):
            conditional[:, branch] = softmax(linear(f"child_heads.{p}"), axis=1)
    else:
        logits = linear("leaf_head") if kind == "flat" else (
            embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        ) @ state["text_embeddings"].T * state["scale"]
        known = softmax(logits, axis=1)
        parents = np.column_stack([known[:, branch].sum(axis=1) for branch in branches])
        conditional = np.empty_like(known)
        for branch in branches:
            conditional[:, branch] = softmax(logits[:, branch], axis=1)
        energy = logits - logits.mean(axis=1, keepdims=True) if kind == "flat" else logits
    route = parents.argmax(axis=1)
    leaf_route = np.where(parent_index[None, :] == route[:, None], conditional, -1).argmax(axis=1)
    return {
        "parents": parents, "conditional": conditional, "route": route, "leaf_route": leaf_route,
        "parent_score": 1 - parents.max(axis=1),
        ("msp", "global"): 1 - known.max(axis=1),
        ("msp", "within-parent"): np.column_stack([1 - conditional[:, branch].max(axis=1) for branch in branches]),
        ("energy", "global"): -logsumexp(energy, axis=1),
        ("energy", "within-parent"): np.column_stack([-logsumexp(energy[:, branch], axis=1) for branch in branches]),
    }


def replay_checks(output, manifests, raw, composed, groups, parent_for_leaf):
    index = json.loads((output / "verification/feature-index.json").read_text())
    maxima = Counter()
    disagreements = 0
    for fold, manifest in manifests.items():
        name = f"competition-dev-{fold}"
        eval_rows = [row for row in manifest["rows"] if row["role"] == "eval"]
        known_parents = manifest["known_superclass_ids"]
        known_leaves = manifest["known_subclass_ids"]
        parent_index = np.array([known_parents.index(parent_for_leaf[leaf]) for leaf in known_leaves])
        for backbone in (CLIP, VIT):
            arrays = {}
            group = [entry for entry in index[name] if entry["backbone"] == backbone]
            require(len(group) == 3 and {entry["role"] for entry in group} == {"fit", "known_val", "eval"}, f"Unexpected feature-role index for {name}/{backbone}")
            for entry in group:
                role = entry["role"]
                expected = [row["image_id"] for row in manifest["rows"] if row["role"] == role]
                dimension = 512 if backbone == CLIP else 768
                require(entry["finite"] and entry["image_ids"] == expected and entry["embedding_shape"] == [len(expected), dimension], f"Feature index differs for {name}/{backbone}/{role}")
                if role != "fit":
                    batch = torch.load(output / name / "features" / entry["name"], weights_only=True, map_location="cpu")
                    require([list(value) for value in batch["image_ids"]] == expected and list(batch["embeddings"].shape) == entry["embedding_shape"], "Stored embedding rows differ from feature index")
                    arrays[role] = batch["embeddings"].numpy()
                    require(np.isfinite(arrays[role]).all(), "Nonfinite replay embedding")
            cp_dir = output / name / "checkpoints"
            candidates = [torch.load(path, weights_only=True, map_location="cpu") for path in cp_dir.glob("*.pt")]
            checkpoints = [checkpoint for checkpoint in candidates if checkpoint["backbone"] == backbone]
            require(len(checkpoints) == (3 if backbone == CLIP else 2) and {(backbone, cp["classifier"]) for cp in checkpoints} == {setup for setup in SETUPS if setup[0] == backbone}, "Unexpected proxy classifier checkpoints")
            for checkpoint in checkpoints:
                kind = checkpoint["classifier"]
                require(checkpoint["split_identity"] == manifest["identity"] and list(checkpoint["parent_ids"]) == known_parents and list(checkpoint["leaf_ids"]) == known_leaves and list(checkpoint["parent_by_child"]) == parent_index.tolist(), "Checkpoint hierarchy differs from the frozen fold")
                fit = replay_distribution(arrays["known_val"], checkpoint, parent_index)
                evaluation = replay_distribution(arrays["eval"], checkpoint, parent_index)
                parent_calibrator = groups["parent", backbone, kind, "msp", "global"]["held_out_calibrators"][str(fold)]
                q_parent = predict(parent_calibrator, evaluation["parent_score"].astype(float))
                p_parent = (1 - q_parent[:, None]) * evaluation["parents"]
                cut_parent = np.sort(fit["parent_score"])[ceil(0.95 * len(fit["route"])) - 1]
                accept_parent = evaluation["parent_score"] <= cut_parent
                for score, scope in VARIANTS:
                    eval_score, val_score = evaluation[score, scope], fit[score, scope]
                    rows_for_variant = [raw[fold, *row["image_id"], backbone, kind, score, scope] for row in eval_rows]
                    saved = [composed[fold, *row["image_id"], backbone, kind, score, scope] for row in eval_rows]
                    exact_parent = np.array([float(row["parent_score"]) for row in rows_for_variant])
                    close(evaluation["parent_score"], exact_parent, (name, backbone, kind, "parent score replay"), atol=2e-5)
                    maxima["parent MSP"] = max(maxima["parent MSP"], np.max(abs(evaluation["parent_score"] - exact_parent)))
                    if scope == "within-parent":
                        val_score = val_score[np.arange(len(val_score)), fit["route"]]
                        routed = eval_score[np.arange(len(eval_score)), evaluation["route"]]
                    else:
                        routed = eval_score
                    cut_child = np.sort(val_score)[ceil(0.95 * len(val_score)) - 1]
                    for i, row in enumerate(rows_for_variant):
                        if row["cohort"] == "C":
                            continue
                        true_branch = known_parents.index(int(row["true_parent_id"]))
                        value = eval_score[i, true_branch] if scope == "within-parent" else eval_score[i]
                        delta = abs(value - float(row["child_score"]))
                        require(delta <= (5e-5 if score == "energy" else 2e-5), f"Raw child score differs for {name}/{backbone}/{kind}/{score}/{scope}/{row['image_filename']}")
                        maxima[f"child {score}"] = max(maxima[f"child {score}"], delta)
                    child_calibrator = groups["child", backbone, kind, score, scope]["held_out_calibrators"][str(fold)]
                    q_child = predict(child_calibrator, eval_score.astype(float))
                    if q_child.ndim == 1:
                        q_child = np.repeat(q_child[:, None], 2, axis=1)
                    known = (p_parent * (1 - q_child))[:, parent_index] * evaluation["conditional"]
                    leaf = np.column_stack((known, q_parent + (p_parent * q_child).sum(axis=1)))
                    saved_parent = np.array([json.loads(row["parent_probabilities"]) for row in saved])
                    saved_leaf = np.array([json.loads(row["leaf_probabilities"]) for row in saved])
                    close(np.column_stack((p_parent, q_parent)), saved_parent, (name, backbone, kind, score, scope, "replayed parent vector"), atol=5e-5)
                    close(leaf, saved_leaf, (name, backbone, kind, score, scope, "replayed leaf vector"), atol=5e-5)
                    maxima["composed parent probability"] = max(maxima["composed parent probability"], np.max(abs(np.column_stack((p_parent, q_parent)) - saved_parent)))
                    maxima["composed leaf probability"] = max(maxima["composed leaf probability"], np.max(abs(leaf - saved_leaf)))
                    hard_parent = np.where(accept_parent, np.array(known_parents)[evaluation["route"]], 3)
                    hard_leaf = np.where(accept_parent & (routed <= cut_child), np.array(known_leaves)[evaluation["leaf_route"]], 87)
                    for row, hp, hl in zip(saved, hard_parent, hard_leaf, strict=True):
                        require((int(row["hard_parent_id"]), int(row["hard_leaf_id"])) == (hp, hl), f"Independent hard gate replay differs: {name}/{backbone}/{kind}/{score}/{scope}/{row['image_filename']}")
                        disagreements += (hp, hl) != (int(row["marginal_parent_id"]), int(row["marginal_leaf_id"]))
    return disagreements, maxima


def audit_proxy(root: Path) -> None:
    output = root / "results/course/competition-dev"
    manifests = {}
    truth = {}
    seen_leaves = set()
    groups_by_fold = []
    for path in sorted((output / "manifests").glob("*.json")):
        manifest = json.loads(path.read_text())
        fold = manifest["split_index"]
        manifests[fold] = manifest
        frozen = root / "results/course/manifests" / path.name
        require(path.read_bytes() == frozen.read_bytes(), f"Proxy manifest differs from frozen input {path.name}")
        eval_rows = [row for row in manifest["rows"] if row["role"] == "eval"]
        groups_by_fold.append(tuple(sum(row["cohort"] == cohort for row in eval_rows) for cohort in "ABC"))
        leaves = {row["subclass_index"] for row in eval_rows if row["cohort"] == "B"}
        require(not seen_leaves & leaves, "Novel child identities repeat across proxy folds")
        seen_leaves.update(leaves)
        truth.update({(fold, *row["image_id"]): row for row in eval_rows})
    require(set(manifests) == {0, 1, 2} and groups_by_fold == [(129, 10, 67), (125, 8, 67), (117, 9, 74)], "Proxy fold support differs from the frozen plan")
    images = {key[1:] for key in truth}
    fit = {tuple(row["image_id"]) for manifest in manifests.values() for row in manifest["rows"] if row["role"] in ("fit", "known_val")}
    require(len(images) == len(truth) == 606 and not images & fit, "Proxy image reuse or head-fit leakage")
    raw = unique_index(rows(output / "proxy_scores.csv"), lambda row: (*image_key(row), *setup_key(row), *variant_key(row)))
    composed = unique_index(rows(output / "composed_probabilities.csv.gz"), lambda row: (*image_key(row), *setup_key(row), *variant_key(row)))
    expected = {(*image, *setup, *variant) for image in truth for setup in SETUPS for variant in VARIANTS}
    require(raw.keys() == composed.keys() == expected, "Raw and composed rows do not cover the complete proxy grid")
    parent_scores = {}
    for key, row in raw.items():
        known = truth[key[:3]]
        labels = (row["cohort"], int(row["true_parent_id"]), int(row["true_leaf_id"]))
        require(labels == (known["cohort"], known["superclass_index"], known["subclass_index"]), f"Proxy row truth mismatch {key}")
        require(row["split_identity"] == manifests[key[0]]["identity"], f"Proxy split identity mismatch {key}")
        require(parent_scores.setdefault(key[:5], row["parent_score"]) == row["parent_score"], f"Parent score changes across child variants {key}")
        require(row["child_score"] == "" if row["cohort"] == "C" else np.isfinite(float(row["child_score"])), f"Unexpected child score support {key}")
        require(np.isfinite(float(row["parent_score"])), f"Nonfinite parent score {key}")
    support = unique_index(rows(output / "child_support.csv"), lambda row: (row["fold"], int(row["true_parent_id"])))
    require(len(support) == 12, "Expected one child-support row per fold or pool and parent")
    for fold in ("0", "1", "2", "pooled"):
        for parent in range(3):
            expected_counts = Counter(row["cohort"] for key, row in truth.items() if (fold == "pooled" or key[0] == int(fold)) and row["superclass_index"] == parent)
            require((int(support[fold, parent]["seen_child"]), int(support[fold, parent]["novel_child"])) == (expected_counts["A"], expected_counts["B"]), "Child support does not match labeled true-parent counts")

    groups, posterior = probability_checks(output, raw)
    parent_for_leaf = {int(row["subclass_index"]): int(row["superclass_index"]) for row in rows(root / "data/train_data.csv")}
    for key, row in composed.items():
        fold, part, fname, backbone, kind, score, scope = key
        for field in ("cohort", "true_parent_id", "true_leaf_id", "split_identity"):
            require(row[field] == raw[key][field], f"Composed metadata differs from raw proxy row for {key}")
        s_ids, c_ids = (json.loads(row[f"{level}_ids"]) for level in ("parent", "leaf"))
        parents, leaves = (np.array(json.loads(row[f"{level}_probabilities"])) for level in ("parent", "leaf"))
        require(s_ids == manifests[fold]["known_superclass_ids"] + [3] and c_ids == manifests[fold]["known_subclass_ids"] + [87] and parents.shape == (3,) and leaves.shape == (55,), f"Invalid compact numeric layout {key}")
        require(np.isfinite(parents).all() and np.isfinite(leaves).all() and min(parents) >= 0 and min(leaves) >= 0 and leaves[-1] >= parents[-1], f"Invalid probability mass {key}")
        close([parents.sum(), leaves.sum()], [1, 1], (key, "normalized vectors"), atol=1e-6)
        require((s_ids[int(parents.argmax())], c_ids[int(leaves.argmax())]) == (int(row["marginal_parent_id"]), int(row["marginal_leaf_id"])), f"Marginal decoder differs for {key}")
        q_parent = posterior["parent", backbone, kind, "msp", "global", fold, part, fname]
        close(parents[-1], float(q_parent["held_out_probability"]), (key, "novel-parent mass"))
        if row["cohort"] != "C":
            q_child = posterior["child", backbone, kind, score, scope, fold, part, fname]
            parent = int(row["true_parent_id"])
            known_mass = sum(value for child, value in zip(c_ids[:-1], leaves[:-1], strict=True) if parent_for_leaf[child] == parent)
            expected_mass = parents[s_ids.index(parent)] * (1 - float(q_child["held_out_probability"]))
            close(known_mass, expected_mass, (key, "true-parent branch mass"), atol=1e-6)
    disagreements, maxima = replay_checks(output, manifests, raw, composed, groups, parent_for_leaf)
    print(f"Proxy folds A/B/C {groups_by_fold}. 606 distinct images; 12 disjoint novel-child identities, {len(seen_leaves)} observed.")
    print("Recomputed 100 logistic fits, 100 reliability rows, 10,990 gate posteriors, and 12,120 composed rows from 15 checkpoints and 12 cached evaluation/validation partitions.")
    print(f"All proxy hard decisions replayed. Marginal and parent-first pairs differ on {disagreements:,} rows.")
    print("Maximum CPU replay absolute deltas " + ", ".join(f"{field}={value:.3g}" for field, value in sorted(maxima.items())))
