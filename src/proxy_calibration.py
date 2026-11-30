"""Fit and report competition novelty calibrators on the proxy scores."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from math import isnan
from pathlib import Path

import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.calibrate import LOGISTIC_SETTINGS, LogisticCalibrator, fit_logistic_calibrator


_GROUP_FIELDS = ("gate", "backbone", "classifier", "score", "scope")
_IMAGE_FIELDS = (
    "fold", "image_partition", "image_filename", "cohort", "true_parent_id", "true_leaf_id",
)


def _score_range(scores: torch.Tensor) -> tuple[float | None, float | None]:
    if scores.numel():
        return scores.min().item(), scores.max().item()
    return None, None


def _evaluate_group(
    group: dict, rows: Sequence[dict], folds: Sequence[int]
) -> tuple[dict[int | str, LogisticCalibrator | None], list[dict], list[dict]]:
    gate = group["gate"]
    positive_cohort = "C" if gate == "parent" else "B"
    scores = torch.tensor([row[f"{gate}_score"] for row in rows], dtype=torch.float64)
    novel = torch.tensor([row["cohort"] == positive_cohort for row in rows], dtype=torch.bool)
    fold_ids = torch.tensor([row["fold"] for row in rows], dtype=torch.int64)
    held_out = torch.full_like(scores, torch.nan)
    pooled = torch.full_like(scores, torch.nan)
    models = {}
    reliability = []
    for fold in (*folds, "pooled"):
        eval_mask = fold_ids == fold if fold != "pooled" else torch.zeros_like(novel)
        fit_scores, eval_scores = scores[~eval_mask], scores[eval_mask]
        fit_novel, eval_novel = novel[~eval_mask], novel[eval_mask]
        calibrator = fit_logistic_calibrator(fit_scores, fit_novel)
        models[fold] = calibrator
        fit_positive, eval_positive = fit_novel.sum().item(), eval_novel.sum().item()
        n_fit, n_eval = fit_scores.numel(), eval_scores.numel()
        fit_min, fit_max = _score_range(fit_scores)
        eval_min, eval_max = _score_range(eval_scores)
        brier = binary_log_loss = auroc = None
        if calibrator is not None:
            if fold == "pooled":
                pooled = calibrator.predict(scores)
            elif n_eval:
                probabilities = calibrator.predict(eval_scores)
                held_out[eval_mask] = probabilities
                labels, predictions = eval_novel.numpy(), probabilities.numpy()
                brier = brier_score_loss(labels, predictions)
                binary_log_loss = log_loss(labels, predictions, labels=[False, True])
                if 0 < eval_positive < n_eval:
                    auroc = roc_auc_score(labels, predictions)
        reliability.append({
            **group, "fold": fold, "n_fit": n_fit, "n_eval": n_eval,
            "fit_positive": fit_positive, "fit_negative": n_fit - fit_positive,
            "eval_positive": eval_positive, "eval_negative": n_eval - eval_positive,
            "fit_score_min": fit_min, "fit_score_max": fit_max,
            "eval_score_min": eval_min, "eval_score_max": eval_max,
            "brier": brier, "log_loss": binary_log_loss, "auroc": auroc,
        })

    probability_rows = [
        {
            **group,
            **{field: row[field] for field in _IMAGE_FIELDS},
            "raw_score": score,
            "is_novel": int(is_novel),
            "held_out_probability": None if isnan(held_out_q) else held_out_q,
            "pooled_probability": None if isnan(pooled_q) else pooled_q,
        }
        for row, score, is_novel, held_out_q, pooled_q in zip(
            rows, scores.tolist(), novel.tolist(), held_out.tolist(), pooled.tolist(), strict=True
        )
    ]
    return models, reliability, probability_rows


def _write_csv(path: Path, fields: Sequence[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_proxy_calibration(
    output: Path, rows: Sequence[dict], parent_ids: Sequence[int]
) -> tuple[
    dict[tuple[int, str, str], LogisticCalibrator | None],
    dict[tuple[int, str, str, str, str], LogisticCalibrator | None],
]:
    """Write the proxy reports and return the held-out models for both gates."""
    images = {}
    novel_child_folds = {}
    groups = defaultdict(dict)
    for row in rows:
        image_id = row["image_partition"], row["image_filename"]
        assignment = tuple(row[field] for field in _IMAGE_FIELDS)
        if images.setdefault(image_id, assignment) != assignment:
            raise ValueError(f"Proxy image {image_id} has multiple fold or label assignments")
        if row["cohort"] == "B":
            leaf = row["true_leaf_id"]
            if novel_child_folds.setdefault(leaf, row["fold"]) != row["fold"]:
                raise ValueError(f"Novel-child ID {leaf} occurs in multiple proxy folds")

        setup = row["backbone"], row["classifier"]
        parent_row = groups["parent", *setup, "msp", "global"].setdefault(image_id, row)
        if parent_row["parent_score"] != row["parent_score"]:
            raise ValueError(f"Parent scores disagree across variants for {setup}, {image_id}")
        child_group = groups["child", *setup, row["score"], row["scope"]]
        if image_id in child_group:
            raise ValueError(f"Proxy image {image_id} has duplicate score rows for a group")
        child_group[image_id] = row

    folds = sorted({assignment[0] for assignment in images.values()})
    support = Counter((fold, parent, cohort) for fold, _, _, cohort, parent, _ in images.values())
    child_support = [
        {
            "fold": fold, "true_parent_id": parent,
            "seen_child": sum(support[key, parent, "A"] for key in included),
            "novel_child": sum(support[key, parent, "B"] for key in included),
        }
        for fold, included in [*((fold, [fold]) for fold in folds), ("pooled", folds)]
        for parent in parent_ids
    ]
    calibrators = {
        "parent": [],
        "child": [],
        "logistic_settings": {
            **LOGISTIC_SETTINGS,
            "penalty": "l2",
            "class_weight": None,
            "standardization": "Fit mean and population standard deviation, with unit scale for constant scores",
        },
        "transfer": {
            "proxy_known_parent_count": 2,
            "final_known_parent_count": 3,
            "proxy_parent_msp_range": [0.0, 0.5],
            "final_parent_msp_range": [0.0, 2 / 3],
            "note": (
                "Proxy models route among two known parents and the final model routes among "
                "three. The known hierarchy can shift score distributions. The parent MSP "
                "ranges are theoretical. The reliability report includes observed proxy score "
                "ranges and metrics computed from held-out fold probabilities."
            ),
        },
    }
    parent_models = {}
    child_models = {}
    reliability = []
    probabilities = []
    for key, unique_rows in groups.items():
        gate, backbone, classifier, score, scope = key
        group = dict(zip(_GROUP_FIELDS, key, strict=True))
        group_rows = [
            row for row in unique_rows.values() if gate == "parent" or row["cohort"] in ("A", "B")
        ]
        models, group_reliability, group_probabilities = _evaluate_group(group, group_rows, folds)
        if gate == "parent":
            fields = {"backbone": backbone, "classifier": classifier}
            parent_models.update({(fold, backbone, classifier): models[fold] for fold in folds})
        else:
            fields = {"backbone": backbone, "classifier": classifier, "score": score, "scope": scope}
            child_models.update({
                (fold, backbone, classifier, score, scope): models[fold] for fold in folds
            })
        fitted = models["pooled"]
        calibrators[gate].append({
            **fields, "calibrator": asdict(fitted) if fitted is not None else None,
            "held_out_calibrators": {
                str(fold): asdict(models[fold]) if models[fold] is not None else None for fold in folds
            },
        })
        reliability.extend(group_reliability)
        probabilities.extend(group_probabilities)

    output.mkdir(parents=True, exist_ok=True)
    (output / "calibrators.json").write_text(
        json.dumps(calibrators, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    _write_csv(
        output / "reliability.csv",
        (*_GROUP_FIELDS, "fold", "n_fit", "n_eval", "fit_positive", "fit_negative",
         "eval_positive", "eval_negative", "fit_score_min", "fit_score_max", "eval_score_min",
         "eval_score_max", "brier", "log_loss", "auroc"),
        reliability,
    )
    _write_csv(
        output / "probabilities.csv",
        (*_GROUP_FIELDS, *_IMAGE_FIELDS, "raw_score", "is_novel", "held_out_probability",
         "pooled_probability"),
        probabilities,
    )
    _write_csv(
        output / "child_support.csv",
        ("fold", "true_parent_id", "seen_child", "novel_child"),
        child_support,
    )
    return parent_models, child_models
