"""Audit the course release, check the pipeline, or run research holdouts."""

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import nullcontext
import csv
from dataclasses import asdict, dataclass, replace
from functools import partial
import gzip
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import subprocess
from time import perf_counter

import torch
from PIL import Image
from torch import nn

from src.backbones import FrozenBackbone, load_clip, load_supervised_vit, require_device
from src.calibrate import (
    HardPredictions, calibrated_probabilities, compose_probabilities, decode_predictions, fit_threshold,
)
from src.config import RunConfig, load_config
from src.data.course import (
    CourseData, CourseHierarchy, ImageRecord, NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID, audit_course_data,
    open_course_data,
)
from src.data.mock import build_mock_course
from src.data.splits import SplitManifest, SplitRow, build_course_splits
from src.features import extract_features
from src.heads import (
    CLIPZeroShot, ClassifierOutput, ClassLayout, FlatHead, HierarchicalHead, fit_heads,
    flat_distribution,
)
from src.metrics import competition_metrics, research_metrics
from src.scores import ClassifierKind, Routing, Scope, Score, route_parent, score_children


COVERAGES = (0.25, 0.5, 1.0)
SCORES: tuple[Score, ...] = ("msp", "energy")
SCOPES: tuple[Scope, ...] = ("global", "within-parent")
MOCK_HEAD_EPOCHS = 2
SMOKE_HEAD_EPOCHS = 2
RESEARCH_HEAD_EPOCHS = 20
COURSE_TEST_IMAGES = 11180


@dataclass(frozen=True)
class ConditionScores:
    metrics: dict
    routing: Routing
    child_scores: torch.Tensor | None
    predictions: HardPredictions
    validation_routing: Routing
    validation_child_scores: torch.Tensor | None


def evaluate_condition(
    validation: ClassifierOutput,
    evaluation: ClassifierOutput,
    records: Sequence[ImageRecord],
    classifier_kind: ClassifierKind,
    *,
    parent_only: bool = False,
) -> Iterator[ConditionScores]:
    """Evaluate novelty scores at one matched coverage and seed."""
    validation_routing = route_parent(validation)
    evaluation_routing = route_parent(evaluation)
    parent_gate = fit_threshold(validation_routing.parent_score)
    if parent_only:
        predictions = decode_predictions(
            evaluation.layout, evaluation_routing, None,
            parent_threshold=parent_gate, child_threshold=None,
        )
        metrics = research_metrics(
            records, evaluation.layout, evaluation_routing, parent_threshold=parent_gate,
        )
        row = {
            "score": "msp",
            "scope": "global",
            "parent_threshold": parent_gate.value if parent_gate is not None else None,
            "parent_validation_support": parent_gate.support if parent_gate is not None else 0,
            "parent_validation_acceptance": metrics.parent_validation_acceptance,
            "support_a": metrics.counts.a,
            "support_b": metrics.counts.b,
            "support_c": metrics.counts.c,
            "parent_sfr": metrics.parent_sfr,
            "parent_auroc": metrics.parent_auroc,
            "parent_accuracy_a": metrics.parent_accuracy_a,
            "parent_accuracy_b": metrics.parent_accuracy_b,
            "predicted_novel_parent": (
                (predictions.parent_ids == NOVEL_SUPERCLASS_ID).count_nonzero().item()
                if predictions.parent_ids is not None else None
            ),
        }
        yield ConditionScores(row, evaluation_routing, None, predictions, validation_routing, None)
        return
    for score in SCORES:
        validation_scores = score_children(validation, classifier_kind=classifier_kind, score=score)
        evaluation_scores = score_children(evaluation, classifier_kind=classifier_kind, score=score)
        for scope in SCOPES:
            validation_child_scores = validation_scores.select(scope, validation_routing.parent_index)
            child_gate = fit_threshold(validation_child_scores)
            child_scores = evaluation_scores.select(scope, evaluation_routing.parent_index)
            predictions = decode_predictions(
                evaluation.layout,
                evaluation_routing,
                child_scores,
                parent_threshold=parent_gate,
                child_threshold=child_gate,
            )
            metrics = asdict(research_metrics(
                records,
                evaluation.layout,
                evaluation_routing,
                child_scores=child_scores,
                parent_threshold=parent_gate,
                child_threshold=child_gate,
            ))
            counts = metrics.pop("counts")
            row = {
                "score": score,
                "scope": scope,
                "parent_threshold": parent_gate.value if parent_gate is not None else None,
                "child_threshold": child_gate.value if child_gate is not None else None,
                "parent_validation_support": parent_gate.support if parent_gate is not None else 0,
                "child_validation_support": child_gate.support if child_gate is not None else 0,
                **{f"support_{name}": count for name, count in counts.items()},
                **metrics,
                "predicted_novel_parent": (
                    (predictions.parent_ids == NOVEL_SUPERCLASS_ID).count_nonzero().item()
                    if predictions.parent_ids is not None else None
                ),
                "predicted_novel_leaf": (
                    (predictions.leaf_ids == NOVEL_SUBCLASS_ID).count_nonzero().item()
                    if predictions.leaf_ids is not None else None
                ),
            }
            yield ConditionScores(
                row, evaluation_routing, child_scores, predictions,
                validation_routing, validation_child_scores,
            )


def _coverage_conditions(config: RunConfig) -> list[tuple[float, int | None]]:
    return [
        (coverage, seed)
        for coverage in COVERAGES
        for seed in ((None,) if coverage == 1.0 else dict.fromkeys(config.mask_seeds))
    ]


def load_classifier_checkpoint(
    path: Path, layout: ClassLayout, *, split_identity: str, device: str
) -> nn.Module:
    """Reload saved classifier weights against the manifest that defined their columns."""
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["split_identity"] != split_identity:
        raise ValueError(f"Checkpoint does not match the split manifest: {path}")
    if (saved["parent_ids"], saved["leaf_ids"], saved["parent_by_child"]) != (
        layout.superclasses.to_official, layout.subclasses.to_official, layout.parent_by_child
    ):
        raise ValueError(f"Checkpoint does not match the class layout: {path}")
    state = saved["state_dict"]
    kind = saved["classifier"]
    if kind == "clip-zero-shot":
        model = CLIPZeroShot(layout, state["text_embeddings"], state["scale"])
    else:
        head = {"flat": FlatHead, "hierarchical": HierarchicalHead}[kind]
        with torch.random.fork_rng(devices=[]):
            model = head(saved["input_dim"], layout)
    model.load_state_dict(state)
    return model.to(device).eval()


def _store_classifier_checkpoint(
    path: Path, model: nn.Module, kind: ClassifierKind, backbone: FrozenBackbone,
    manifest: SplitManifest, input_dim: int, device: str,
) -> nn.Module:
    layout = model.layout
    torch.save({
        "backbone": backbone.checkpoint,
        "classifier": kind,
        "split_identity": manifest.identity,
        "input_dim": input_dim,
        "parent_ids": layout.superclasses.to_official,
        "leaf_ids": layout.subclasses.to_official,
        "parent_by_child": layout.parent_by_child,
        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
    }, path)
    restored = load_classifier_checkpoint(path, layout, split_identity=manifest.identity, device=device)
    torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
    return restored


def _run_learned_heads(
    config: RunConfig,
    hierarchy: CourseHierarchy,
    manifest: SplitManifest,
    read_image: Callable[[ImageRecord], Image.Image],
    backbone: FrozenBackbone,
    *,
    dataset: str,
    head_epochs: int,
    conditions: Sequence[tuple[float, int | None]] | None = None,
    zero_shot: CLIPZeroShot | None = None,
    write_scores: Callable[[Iterable[dict]], None] | None = None,
    include_validation_scores: bool = False,
    capture_outputs: Callable[[ClassifierKind, ClassifierOutput, ClassifierOutput], None] | None = None,
) -> list[dict]:
    """Fit once on full views, then score matched validation and evaluation features."""
    fit_records = [row.image for row in manifest.rows if row.role == "fit"]
    validation_rows = [row for row in manifest.rows if row.role == "known_val"]
    validation_records = [row.image for row in validation_rows]
    evaluation_rows = [row for row in manifest.rows if row.role == "eval"]
    evaluation_records = [row.image for row in evaluation_rows]
    extract = partial(
        extract_features,
        read_image=read_image,
        backbone=backbone,
        cache_dir=config.output_root / "features",
        dataset=dataset,
        split_identity=manifest.identity,
        batch_size=config.feature_batch_size,
    )

    def features(records, *, role, coverage, mask_seed=None):
        batch = extract(records, role=role, coverage=coverage, mask_seed=mask_seed)
        if not batch.embeddings.isfinite().all():
            raise ValueError(f"Nonfinite {role} embeddings from {backbone.checkpoint}")
        return batch

    fit_features = features(fit_records, role="fit", coverage=1.0)
    flat, hierarchical = fit_heads(
        fit_features, hierarchy, manifest, head_seed=config.head_seed,
        epochs=head_epochs, device=config.device,
    )
    classifiers: dict[ClassifierKind, nn.Module] = {"flat": flat, "hierarchical": hierarchical}
    if zero_shot is not None:
        classifiers["clip-zero-shot"] = zero_shot.to(config.device)

    if write_scores is not None or capture_outputs is not None:
        directory = config.output_root / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        backbone_name = backbone.checkpoint.replace(":", "-").replace("/", "-")
        for kind, model in classifiers.items():
            path = directory / f"{backbone_name}.{kind}.pt"
            classifiers[kind] = _store_classifier_checkpoint(
                path, model, kind, backbone, manifest, fit_features.embeddings.shape[1], config.device,
            )

    if conditions is None:
        conditions = _coverage_conditions(config)
    parent_only = manifest.profile == "research-parent"
    rows = []
    for coverage, seed in conditions:
        evaluation = features(
            evaluation_records, role="eval", coverage=coverage, mask_seed=seed
        ).embeddings.to(config.device)
        validation = (
            features(validation_records, role="known_val", coverage=coverage, mask_seed=seed)
            .embeddings.to(config.device)
            if validation_records else evaluation[:0]
        )
        with torch.inference_mode():
            for kind, classifier in classifiers.items():
                condition = {
                    "split": manifest.name,
                    "split_identity": manifest.identity,
                    "backbone": backbone.checkpoint,
                    "classifier": kind,
                    "coverage": coverage,
                    "mask_seed": seed,
                }
                validation_output, evaluation_output = classifier(validation), classifier(evaluation)
                if capture_outputs is not None:
                    capture_outputs(kind, validation_output, evaluation_output)
                    continue
                for scores in evaluate_condition(
                    validation_output, evaluation_output, evaluation_records, kind, parent_only=parent_only,
                ):
                    metrics = scores.metrics
                    if parent_only:
                        metrics["held_out_parent_id"] = manifest.split_index
                    if not all(isfinite(value) for value in metrics.values() if isinstance(value, float)):
                        raise ValueError(f"Nonfinite metrics for {backbone.checkpoint} {kind}")
                    rows.append({**condition, **metrics})
                    if write_scores is not None:
                        key = {**condition, "score": metrics["score"], "scope": metrics["scope"]}
                        layout = evaluation_output.layout
                        write_scores(_score_rows(
                            key, evaluation_rows, layout, scores.routing, scores.child_scores,
                            scores.predictions,
                        ))
                        if include_validation_scores:
                            write_scores(_score_rows(
                                key, validation_rows, layout, scores.validation_routing,
                                scores.validation_child_scores,
                            ))
    return rows


def _score_rows(
    condition: dict, rows: Sequence[SplitRow], layout: ClassLayout, routing: Routing,
    child_scores: torch.Tensor | None, predictions: HardPredictions | None = None,
) -> Iterator[dict]:
    parent_ids = predictions.parent_ids if predictions is not None else None
    leaf_ids = predictions.leaf_ids if predictions is not None else None
    for row, parent_score, child_score, parent, leaf, parent_id, leaf_id in zip(
        rows, routing.parent_score.tolist(),
        child_scores.tolist() if child_scores is not None else [None] * len(rows),
        routing.parent_index.tolist(), routing.child_index.tolist(),
        parent_ids.tolist() if parent_ids is not None else [None] * len(rows),
        leaf_ids.tolist() if leaf_ids is not None else [None] * len(rows), strict=True,
    ):
        if not isfinite(parent_score) or (child_score is not None and not isfinite(child_score)):
            raise ValueError(f"Nonfinite novelty score for {row.image.image_id}")
        score_row = {
            **condition,
            "role": row.role,
            "image_partition": row.image.partition,
            "image_filename": row.image.filename,
            "cohort": row.cohort,
            "true_parent_id": row.image.superclass_index,
            "true_leaf_id": row.image.subclass_index,
            "parent_score": parent_score,
        }
        if child_score is not None:
            score_row["child_score"] = child_score
        score_row["routed_parent_id"] = layout.superclasses.to_official[parent]
        if child_score is not None:
            score_row["routed_leaf_id"] = layout.subclasses.to_official[leaf]
        score_row["predicted_parent_id"] = parent_id
        if child_score is not None:
            score_row["predicted_leaf_id"] = leaf_id
        yield score_row


def _probability_check(hierarchy: CourseHierarchy, manifest: SplitManifest) -> dict:
    """Use crafted full-view scores and novelty masses to exercise each path."""
    layout = ClassLayout.from_split(hierarchy, manifest)
    records = [next(row.image for row in manifest.rows if row.cohort == cohort) for cohort in "ABC"]
    # A accepts both gates, B rejects the child, and C rejects only the parent gate.
    weights = torch.tensor([[6.0, 1, 2, 1], [4, 1, 4, 1], [4, 4, 1, 1]])
    output = flat_distribution(weights.log(), layout)
    routing = route_parent(output)
    scores = score_children(output, classifier_kind="flat", score="msp")
    predictions = decode_predictions(
        layout,
        routing,
        scores.select("within-parent", routing.parent_index),
        parent_threshold=fit_threshold(torch.tensor([0.25] * 19 + [0.5])),
        child_threshold=fit_threshold(torch.tensor([0.30] * 19 + [0.5])),
    )
    # B contributes to the novel leaf through known branches, C through the novel parent.
    probabilities = compose_probabilities(
        output,
        torch.tensor([0.0, 0.0, 1.0]),
        torch.tensor([[0.0, 0.0], [0.5, 0.5], [0.0, 0.0]]),
    )
    return {
        "coverage": 1.0,
        "cohorts": list("ABC"),
        "image_ids": [record.image_id for record in records],
        "parent_ids": probabilities.parent_ids,
        "leaf_ids": probabilities.leaf_ids,
        "parent_probs": probabilities.parent_probs.tolist(),
        "leaf_probs": probabilities.leaf_probs.tolist(),
        "predicted_parent_ids": predictions.parent_ids.tolist(),
        "predicted_leaf_ids": predictions.leaf_ids.tolist(),
        "parent_accepted": predictions.parent_accepted.tolist(),
        "child_accepted": predictions.child_accepted.tolist(),
        "competition_metrics": asdict(competition_metrics(
            records, layout, decoder="parent-first", hard_predictions=predictions,
            probabilities=probabilities,
        )),
    }


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_mock(config: RunConfig) -> Path:
    """Run the complete offline mock grid and write its reproducibility artifacts."""
    course = build_mock_course(config.split_seed)
    manifest = course.manifest
    backbone = FrozenBackbone(
        nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(1)),
        checkpoint="mock-rgb",
        device=config.device,
    )
    rows = _run_learned_heads(
        config, course.hierarchy, manifest, course.read_image, backbone,
        dataset="mock-v1", head_epochs=MOCK_HEAD_EPOCHS,
    )
    output = config.output_root
    config.write_resolved(output)
    manifest_path = manifest.write(output / "manifests")
    _write_csv(output / "results.csv", rows)
    _write_json(output / "probability_check.json", _probability_check(course.hierarchy, manifest))
    _write_json(output / "run_metadata.json", {
        "profile": config.profile,
        "split": manifest.name,
        "split_identity": manifest.identity,
        "manifest": str(manifest_path.relative_to(output)),
        "backbone": backbone.checkpoint,
        "device": str(backbone.device),
        "feature_batch_size": config.feature_batch_size,
        "head_seed": config.head_seed,
        "head_epochs": MOCK_HEAD_EPOCHS,
        "fit_images": sum(row.role == "fit" for row in manifest.rows),
        "known_val_images": sum(row.role == "known_val" for row in manifest.rows),
        "eval_images": sum(row.role == "eval" for row in manifest.rows),
        "result_rows": len(rows),
        "coverages": COVERAGES,
        "scores": SCORES,
        "scopes": SCOPES,
    })
    return output


def _smoke_manifest(source: SplitManifest) -> SplitManifest:
    counts = Counter()
    rows = []
    for row in source.rows:
        key = row.role, row.image.subclass_index
        if counts[key] < 2:
            rows.append(row)
            counts[key] += 1
    if len(source.known_superclass_ids) != 3 or not any(row.role == "known_val" for row in rows):
        raise ValueError("The course smoke test requires three known parents and known validation")
    return replace(source, rows=tuple(rows))


def _csv_score_writer(stream) -> Callable[[Iterable[dict]], None]:
    writer = None

    def write(rows: Iterable[dict]) -> None:
        nonlocal writer
        for row in rows:
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)

    return write


def _load_course_models(config, course, manifest, load):
    backbone = load(config.checkpoints, config.device)
    zero_shot = None
    if load is load_clip:
        zero_shot = CLIPZeroShot.from_split(
            backbone, course.hierarchy, manifest, model_name=config.checkpoints.clip_model,
            prompt_template=config.prompt_template,
        )
    return backbone, zero_shot


def _run_course_split(
    config: RunConfig, course: CourseData, source: SplitManifest, dataset: str,
    conditions: Sequence[tuple[float, int | None]], device: torch.device,
    hardware: dict, *, smoke: bool,
) -> list[dict]:
    started = perf_counter()
    cuda = device.type == "cuda"
    output = config.output_root
    manifest = _smoke_manifest(source) if smoke else source
    head_epochs = SMOKE_HEAD_EPOCHS if smoke else RESEARCH_HEAD_EPOCHS
    result_rows, prediction_rows, backbone_stats = [], [], []
    config.write_resolved(output)
    manifest_path = manifest.write(output / "manifests")
    pending_scores = output / "scores.csv.gz.tmp"
    score_stream = (
        nullcontext() if smoke else gzip.open(pending_scores, "wt", encoding="utf-8", newline="", compresslevel=1)
    )

    with score_stream as stream:
        write_scores = prediction_rows.extend if smoke else _csv_score_writer(stream)
        for load in (load_supervised_vit, load_clip):
            backbone_started = perf_counter()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            decoded_images = 0

            def read_image(record):
                nonlocal decoded_images
                decoded_images += 1
                return course.read_image(record)

            backbone, zero_shot = _load_course_models(config, course, manifest, load)
            result_rows.extend(_run_learned_heads(
                config, course.hierarchy, manifest, read_image, backbone, dataset=dataset,
                head_epochs=head_epochs, conditions=conditions, zero_shot=zero_shot,
                write_scores=write_scores, include_validation_scores=not smoke,
            ))
            if cuda:
                torch.cuda.synchronize(device)
            backbone_stats.append({
                "checkpoint": backbone.checkpoint,
                "decoded_images": decoded_images,
                "runtime_seconds": perf_counter() - backbone_started,
                "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
                "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
            })
            print(f"{manifest.name} completed {backbone.checkpoint} ({decoded_images} JPEG decodes)", flush=True)
            del backbone, zero_shot
            if cuda:
                torch.cuda.empty_cache()

    _write_csv(output / "results.csv", result_rows)
    if smoke:
        _write_csv(output / "predictions.csv", prediction_rows)
    else:
        pending_scores.replace(output / "scores.csv.gz")
    role_counts = Counter(row.role for row in manifest.rows)
    _write_json(output / "run_metadata.json", {
        "profile": config.profile,
        "split": manifest.name,
        "split_identity": manifest.identity,
        "source_split_identity": source.identity,
        "dataset_revision": dataset,
        "manifest": str(manifest_path.relative_to(output)),
        **hardware,
        "feature_batch_size": config.feature_batch_size,
        "head_batch_size": 256,
        "head_epochs": head_epochs,
        "head_seed": config.head_seed,
        "fit_images": role_counts["fit"],
        "known_val_images": role_counts["known_val"],
        "eval_images": role_counts["eval"],
        "result_rows": len(result_rows),
        "prediction_rows": len(result_rows) * role_counts["eval"],
        "validation_score_rows": 0 if smoke else len(result_rows) * role_counts["known_val"],
        "conditions": [{"coverage": coverage, "mask_seed": seed} for coverage, seed in conditions],
        "backbones": backbone_stats,
        "runtime_seconds": perf_counter() - started,
    })
    return result_rows


def _device_metadata(device: torch.device) -> dict:
    cuda = device.type == "cuda"
    driver = None
    if cuda:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10,
        ).splitlines()[0].strip()
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if cuda else device.type,
        "driver": driver,
        "torch_version": torch.__version__,
        "torchvision_version": version("torchvision"),
        "open_clip_torch_version": version("open-clip-torch"),
        "cuda_runtime": torch.version.cuda if cuda else None,
    }


def run_research(config: RunConfig, *, smoke_split: int | None = None) -> Path:
    """Run the configured holdouts, or a capped subclass smoke test."""
    if config.data_root is None or config.checkpoints is None:
        raise ValueError("Research requires a course release and checkpoints")
    started = perf_counter()
    device = require_device(config.device)
    hardware = _device_metadata(device)
    with open_course_data(config.data_root, include_test=False) as course:
        splits = [manifest for manifest in build_course_splits(course, split_seed=config.split_seed)
                  if manifest.profile == config.profile]
        if smoke_split is not None:
            source = splits[smoke_split]
            output = config.output_root / "smoke" / source.name
            seed = config.mask_seeds[0]
            smoke_config = replace(config, output_root=output, mask_seeds=(seed,))
            smoke_records = [row.image for row in _smoke_manifest(source).rows]
            dataset = f"course-train:{course.image_revision(smoke_records)}"
            _run_course_split(
                smoke_config, course, source, dataset, ((1.0, None), (0.5, seed)), device,
                hardware, smoke=True,
            )
            return output

        output = config.output_root / config.profile
        config.write_resolved(output)
        conditions = ((1.0, None),) if config.profile == "research-parent" else _coverage_conditions(config)
        dataset = f"course-train:{course.image_revision(course.train)}"
        result_rows = []
        for manifest in splits:
            print(f"Running {manifest.name}", flush=True)
            split_config = replace(config, output_root=output / manifest.name)
            result_rows.extend(_run_course_split(
                split_config, course, manifest, dataset, conditions, device, hardware, smoke=False,
            ))

    _write_csv(output / "results.csv", result_rows)
    _write_json(output / "run_metadata.json", {
        "profile": config.profile,
        "split_identities": {manifest.name: manifest.identity for manifest in splits},
        "dataset_revision": dataset,
        **hardware,
        "feature_batch_size": config.feature_batch_size,
        "head_batch_size": 256,
        "head_epochs": RESEARCH_HEAD_EPOCHS,
        "head_seed": config.head_seed,
        "mask_seeds": list(dict.fromkeys(seed for _, seed in conditions if seed is not None)),
        "conditions": [{"coverage": coverage, "mask_seed": seed} for coverage, seed in conditions],
        "result_rows": len(result_rows),
        "runtime_seconds": perf_counter() - started,
    })
    return output


def run_competition_dev(config: RunConfig) -> Path:
    """Fit and cross-check probability calibrators on labeled training folds."""
    from src.competition_dev import ProxyOutput, composed_probability_rows, cpu_output, proxy_score_rows
    from src.proxy_calibration import write_proxy_calibration

    if config.data_root is None or config.checkpoints is None:
        raise ValueError("Proxy calibration requires labeled training data and checkpoints")
    started = perf_counter()
    device = require_device(config.device)
    hardware = _device_metadata(device)
    output = config.output_root / "competition-dev"
    config.write_resolved(output)
    outputs = []
    with open_course_data(config.data_root, include_test=False) as course:
        folds = [manifest for manifest in build_course_splits(course, split_seed=config.split_seed)
                 if manifest.profile == "competition-dev"]
        scored_ids = {row.image.image_id for fold in folds for row in fold.rows if row.role == "eval"}
        head_fit_ids = {
            row.image.image_id for fold in folds for row in fold.rows if row.role in ("fit", "known_val")
        }
        if scored_ids & head_fit_ids:
            raise ValueError("A proxy score image appears in a head fit or known-validation partition")
        dataset = f"course-train:{course.image_revision(course.train)}"
        parent_ids = course.hierarchy.known_superclass_ids
        for fold in folds:
            fold.write(output / "manifests")
            rows = tuple(row for row in fold.rows if row.role == "eval")
            fold_config = replace(config, output_root=output / fold.name)
            print(f"Scoring {fold.name} ({len(rows)} proxy images)", flush=True)
            for load in (load_supervised_vit, load_clip):
                backbone, zero_shot = _load_course_models(config, course, fold, load)

                def capture(kind, validation, evaluation):
                    outputs.append(ProxyOutput(
                        fold.split_index, fold.identity, backbone.checkpoint, kind, rows,
                        cpu_output(validation), cpu_output(evaluation),
                    ))

                _run_learned_heads(
                    fold_config, course.hierarchy, fold, course.read_image, backbone,
                    dataset=dataset, head_epochs=RESEARCH_HEAD_EPOCHS,
                    conditions=((1.0, None),), zero_shot=zero_shot, capture_outputs=capture,
                )
                print(f"{fold.name} completed {backbone.checkpoint}", flush=True)
                del backbone, zero_shot
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    raw_rows = [row for model in outputs for row in proxy_score_rows(model)]
    parent_models, child_models = write_proxy_calibration(output, raw_rows, parent_ids)
    _write_csv(output / "proxy_scores.csv", raw_rows)
    with gzip.open(output / "composed_probabilities.csv.gz", "wt", encoding="utf-8", newline="") as stream:
        write = _csv_score_writer(stream)
        for model in outputs:
            write(composed_probability_rows(model, parent_models, child_models))
    _write_json(output / "run_metadata.json", {
        "profile": config.profile,
        "split_identities": {fold.name: fold.identity for fold in folds},
        "dataset_revision": dataset,
        **hardware,
        "feature_batch_size": config.feature_batch_size,
        "head_batch_size": 256,
        "head_epochs": RESEARCH_HEAD_EPOCHS,
        "head_seed": config.head_seed,
        "coverage": 1.0,
        "proxy_image_count": len(scored_ids),
        "raw_score_rows": len(raw_rows),
        "runtime_seconds": perf_counter() - started,
    })
    return output


def run_competition(config: RunConfig) -> Path:
    """Fit on the retained hierarchy and write internal full-view test predictions."""
    from src.competition import example_inventory, load_pooled_calibrators, write_competition_outputs
    from src.competition_selection import select_competition_setup

    if config.data_root is None or config.checkpoints is None:
        raise ValueError("Competition inference requires the course release and checkpoints")
    started = perf_counter()
    evidence = select_competition_setup(config.output_root)
    choice = evidence["selected"]
    calibrator_path = config.output_root / "competition-dev" / "calibrators.json"
    parent_calibrator, child_calibrator = load_pooled_calibrators(calibrator_path, choice)
    output = config.output_root / "competition"
    kind, score, scope = choice["classifier"], choice["score"], choice["scope"]
    config = replace(config, output_root=output, coverage=1.0, score=score, scope=scope)
    device = require_device(config.device)
    hardware = _device_metadata(device)

    with open_course_data(config.data_root) as course:
        if len(course.test) != COURSE_TEST_IMAGES:
            raise ValueError(f"Expected {COURSE_TEST_IMAGES} test images, found {len(course.test)}")
        dataset = f"course-train:{course.image_revision(course.train)}"
        if any(evidence["inputs"][field] != value for field, value in (
            ("dataset_revision", dataset), ("split_seed", config.split_seed), ("head_seed", config.head_seed),
        )):
            raise ValueError("The labeled release and seeds must match the model-selection evidence")
        manifest = next(
            manifest for manifest in build_course_splits(course, split_seed=config.split_seed)
            if manifest.profile == "competition"
        )
        if (manifest.known_superclass_ids, manifest.known_subclass_ids) != (
            tuple(range(NOVEL_SUPERCLASS_ID)), tuple(range(NOVEL_SUBCLASS_ID)),
        ):
            raise ValueError("Competition inference requires the complete 3-parent and 87-subclass hierarchy")
        fit_records = [row.image for row in manifest.rows if row.role == "fit"]
        validation_records = [row.image for row in manifest.rows if row.role == "known_val"]
        test_records = [row.image for row in manifest.rows if row.role == "test"]
        expected_ids = tuple(record.filename for record in course.test)
        example = example_inventory(config.data_root / "example_test_predictions.csv", expected_ids)
        config.write_resolved(output)
        manifest_path = manifest.write(output / "manifests")
        _write_json(output / "model_selection.json", evidence)
        print(f"Selected {choice['backbone']} / {kind} / {score} / {scope}", flush=True)

        load = load_clip if choice["backbone"].startswith("open_clip:") else load_supervised_vit
        cuda = device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        backbone = load(config.checkpoints, config.device)
        if backbone.checkpoint != choice["backbone"]:
            raise ValueError("The configured backbone must match the selected checkpoint")
        extraction = partial(
            extract_features, read_image=course.read_image, backbone=backbone,
            cache_dir=output / "features", split_identity=manifest.identity, coverage=1.0,
            batch_size=config.feature_batch_size,
        )
        if kind == "clip-zero-shot":
            classifier = CLIPZeroShot.from_split(
                backbone, course.hierarchy, manifest, model_name=config.checkpoints.clip_model,
                prompt_template=config.prompt_template,
            ).to(device)
            input_dim = classifier.text_embeddings.shape[1]
        else:
            fit = extraction(fit_records, role="fit", dataset=dataset)
            flat, hierarchical = fit_heads(
                fit, course.hierarchy, manifest, head_seed=config.head_seed,
                epochs=RESEARCH_HEAD_EPOCHS, device=config.device,
            )
            classifier = {"flat": flat, "hierarchical": hierarchical}[kind]
            input_dim = fit.embeddings.shape[1]
        classifier = _store_classifier_checkpoint(
            output / "checkpoint.pt", classifier, kind, backbone, manifest, input_dim, config.device,
        )
        validation = extraction(validation_records, role="known_val", dataset=dataset).embeddings
        with torch.inference_mode():
            val_output = classifier(validation.to(device))
            val_route = route_parent(val_output)
            val_child = score_children(val_output, classifier_kind=kind, score=score)
            parent_threshold = fit_threshold(val_route.parent_score)
            child_threshold = fit_threshold(val_child.select(scope, val_route.parent_index))
        if parent_threshold is None or child_threshold is None:
            raise ValueError("Competition hard predictions require both known-validation thresholds")
        _write_json(output / "thresholds.json", {
            "parent": asdict(parent_threshold), "child": asdict(child_threshold),
        })

        print(f"Scoring {len(test_records):,} full-view test images", flush=True)
        test_dataset = f"course-test:{course.image_revision(test_records)}"
        test = extraction(test_records, role="test", dataset=test_dataset)
        if not test.embeddings.isfinite().all() or any(part != "test" for part, _ in test.image_ids):
            raise ValueError("Expected finite embeddings exclusively from test archive IDs")
        with torch.inference_mode():
            test_output = classifier(test.embeddings.to(device))
            routing = route_parent(test_output)
            children = score_children(test_output, classifier_kind=kind, score=score)
            predictions = decode_predictions(
                test_output.layout, routing, children.select(scope, routing.parent_index),
                parent_threshold=parent_threshold, child_threshold=child_threshold,
            )
            probabilities = calibrated_probabilities(
                test_output, parent_calibrator, child_calibrator, classifier_kind=kind, score=score, scope=scope,
            )
        write_competition_outputs(
            output, tuple(name for _, name in test.image_ids), expected_ids, course.hierarchy,
            predictions, probabilities,
        )

    _write_json(output / "run_metadata.json", {
        "profile": config.profile,
        "split_identity": manifest.identity,
        "manifest": str(manifest_path.relative_to(output)),
        "dataset_revision": dataset,
        "test_revision": test_dataset,
        **hardware,
        "backbone": backbone.checkpoint,
        "classifier": kind,
        "score": score,
        "scope": scope,
        "coverage": 1.0,
        "mask_seed": None,
        "feature_batch_size": config.feature_batch_size,
        "head_seed": config.head_seed,
        "head_epochs": 0 if kind == "clip-zero-shot" else RESEARCH_HEAD_EPOCHS,
        "fit_images": len(fit_records),
        "known_val_images": len(validation_records),
        "test_images": len(expected_ids),
        "hard_decoder": "parent-first",
        "probabilities_available": probabilities is not None,
        "calibrators": {
            "parent": asdict(parent_calibrator) if parent_calibrator is not None else None,
            "child": asdict(child_calibrator) if child_calibrator is not None else None,
        },
        **example,
        "evaluation_scope": "local_project",
        "archive_metrics": None,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if cuda else None,
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if cuda else None,
        "runtime_seconds": perf_counter() - started,
    })
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=(
        "audit-data", "mock", "research-child", "research-parent", "competition-dev", "competition",
    ))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", type=int, choices=range(3))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--all-splits", action="store_true")
    args = parser.parse_args(argv)
    if args.command in ("research-child", "research-parent"):
        if args.all_splits and (args.smoke or args.split is not None):
            parser.error("--all-splits cannot be combined with --split or --smoke")
        if args.command == "research-parent" and not args.all_splits:
            parser.error("research-parent requires --all-splits")
        if not args.all_splits and (not args.smoke or args.split is None):
            parser.error("research-child requires --all-splits or both --split and --smoke")
        config = load_config(args.config, profile=args.command)
        output = run_research(config, smoke_split=args.split)
        print(f"Research results written to {output}")
        return 0
    if args.all_splits or args.smoke or args.split is not None:
        parser.error("--all-splits, --split, and --smoke require a research command")
    if args.command == "competition-dev":
        output = run_competition_dev(load_config(args.config, profile=args.command))
        print(f"Proxy calibration results written to {output}")
        return 0
    if args.command == "competition":
        output = run_competition(load_config(args.config, profile=args.command))
        print(f"Local archive predictions written to {output}")
        return 0
    config = load_config(args.config)
    if args.command == "audit-data":
        if config.data_root is None:
            parser.error("audit-data requires a configuration with a course data_root")
        print(json.dumps(audit_course_data(config.data_root), indent=2))
    else:
        if config.profile != "mock":
            parser.error("mock requires a configuration with profile: mock")
        output = run_mock(config)
        print(f"Mock results written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
