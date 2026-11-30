"""Score out-of-fit proxy examples and compose held-out probability vectors."""

from collections.abc import Iterator
from dataclasses import dataclass, replace
import json

from src.calibrate import (
    LogisticCalibrator, calibrated_probabilities, decode_predictions, fit_threshold, marginal_argmax,
)
from src.data.splits import SplitRow
from src.heads import ClassifierOutput
from src.scores import ClassifierKind, route_parent, score_children


@dataclass(frozen=True)
class ProxyOutput:
    fold: int
    split_identity: str
    backbone: str
    classifier: ClassifierKind
    rows: tuple[SplitRow, ...]
    validation: ClassifierOutput
    evaluation: ClassifierOutput


def cpu_output(output: ClassifierOutput) -> ClassifierOutput:
    """Keep the small proxy outputs after releasing the frozen backbone."""
    return replace(
        output,
        parent_probs=output.parent_probs.cpu(),
        leaf_probs=output.leaf_probs.cpu(),
        conditional_leaf_probs=output.conditional_leaf_probs.cpu(),
        leaf_logits=output.leaf_logits.cpu(),
        parent_logits=output.parent_logits.cpu() if output.parent_logits is not None else None,
    )


def _identifiers(output: ProxyOutput, row: SplitRow) -> dict:
    return {
        "fold": output.fold,
        "split_identity": output.split_identity,
        "image_partition": row.image.partition,
        "image_filename": row.image.filename,
        "cohort": row.cohort,
        "true_parent_id": row.image.superclass_index,
        "true_leaf_id": row.image.subclass_index,
        "backbone": output.backbone,
        "classifier": output.classifier,
    }


def proxy_score_rows(output: ProxyOutput) -> Iterator[dict]:
    """Use each A/B example's true parent column for within-parent calibration."""
    evaluation = output.evaluation
    parent_scores = route_parent(evaluation).parent_score.tolist()
    parent_index = evaluation.layout.superclasses.to_dense
    for score in ("msp", "energy"):
        children = score_children(evaluation, classifier_kind=output.classifier, score=score)
        for row, parent_score, global_score, within in zip(
            output.rows, parent_scores, children.global_score.tolist(),
            children.within_parent.tolist(), strict=True,
        ):
            key = {**_identifiers(output, row), "score": score, "parent_score": parent_score}
            yield {**key, "scope": "global", "child_score": global_score if row.cohort != "C" else None}
            yield {
                **key,
                "scope": "within-parent",
                "child_score": within[parent_index[row.image.superclass_index]] if row.cohort != "C" else None,
            }


def composed_probability_rows(
    output: ProxyOutput,
    parent_models: dict[tuple[int, str, str], LogisticCalibrator | None],
    child_models: dict[tuple[int, str, str, str, str], LogisticCalibrator | None],
) -> Iterator[dict]:
    """Apply held-out calibrators and export marginal and hard decisions separately."""
    evaluation, validation = output.evaluation, output.validation
    routing = route_parent(evaluation)
    validation_routing = route_parent(validation)
    parent_threshold = fit_threshold(validation_routing.parent_score)
    key = (output.fold, output.backbone, output.classifier)
    for score in ("msp", "energy"):
        children = score_children(evaluation, classifier_kind=output.classifier, score=score)
        validation_children = score_children(validation, classifier_kind=output.classifier, score=score)
        for scope in ("global", "within-parent"):
            probs = calibrated_probabilities(
                evaluation, parent_models[key], child_models[(*key, score, scope)],
                classifier_kind=output.classifier, score=score, scope=scope,
            )
            hard = decode_predictions(
                evaluation.layout, routing, children.select(scope, routing.parent_index),
                parent_threshold=parent_threshold,
                child_threshold=fit_threshold(validation_children.select(scope, validation_routing.parent_index)),
            )
            missing = [None] * len(output.rows)
            if probs is None:
                parent_ids = leaf_ids = None
                parent_probs = leaf_probs = marginal_parent = marginal_leaf = missing
            else:
                parent_ids, leaf_ids = json.dumps(probs.parent_ids), json.dumps(probs.leaf_ids)
                parent_probs = [json.dumps(vector) for vector in probs.parent_probs.tolist()]
                leaf_probs = [json.dumps(vector) for vector in probs.leaf_probs.tolist()]
                parent, leaf = marginal_argmax(probs)
                marginal_parent, marginal_leaf = parent.tolist(), leaf.tolist()
            for row, pp, lp, mp, ml, hp, hl in zip(
                output.rows, parent_probs, leaf_probs, marginal_parent, marginal_leaf,
                hard.parent_ids.tolist() if hard.parent_ids is not None else missing,
                hard.leaf_ids.tolist() if hard.leaf_ids is not None else missing, strict=True,
            ):
                yield {
                    **_identifiers(output, row),
                    "score": score,
                    "scope": scope,
                    "parent_ids": parent_ids,
                    "leaf_ids": leaf_ids,
                    "parent_probabilities": pp,
                    "leaf_probabilities": lp,
                    "marginal_parent_id": mp,
                    "marginal_leaf_id": ml,
                    "hard_parent_id": hp,
                    "hard_leaf_id": hl,
                }
