"""Audit the course release and run the mock or real-image pipeline checks."""

import argparse
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
import csv
from dataclasses import asdict, replace
from functools import partial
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
from src.calibrate import HardPredictions, compose_probabilities, decode_predictions, fit_threshold
from src.config import RunConfig, load_config
from src.data.course import (
    CourseHierarchy, ImageRecord, NOVEL_SUBCLASS_ID, NOVEL_SUPERCLASS_ID, audit_course_data,
    open_course_data,
)
from src.data.mock import build_mock_course
from src.data.splits import SplitManifest, build_course_splits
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


def evaluate_condition(
    validation: ClassifierOutput,
    evaluation: ClassifierOutput,
    records: Sequence[ImageRecord],
    classifier_kind: ClassifierKind,
) -> Iterator[tuple[dict, Routing, torch.Tensor, HardPredictions]]:
    """Evaluate all child scores and scopes at one matched coverage and seed."""
    validation_routing = route_parent(validation)
    evaluation_routing = route_parent(evaluation)
    parent_gate = fit_threshold(validation_routing.parent_score)
    for score in SCORES:
        validation_scores = score_children(validation, classifier_kind=classifier_kind, score=score)
        evaluation_scores = score_children(evaluation, classifier_kind=classifier_kind, score=score)
        for scope in SCOPES:
            child_gate = fit_threshold(validation_scores.select(scope, validation_routing.parent_index))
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
            yield row, evaluation_routing, child_scores, predictions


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
    prediction_rows: list[dict] | None = None,
) -> list[dict]:
    """Fit once on full views, then score matched validation and evaluation features."""
    fit_records = [row.image for row in manifest.rows if row.role == "fit"]
    validation_records = [row.image for row in manifest.rows if row.role == "known_val"]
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

    if prediction_rows is not None:
        directory = config.output_root / "checkpoints"
        directory.mkdir(parents=True, exist_ok=True)
        backbone_name = backbone.checkpoint.replace(":", "-").replace("/", "-")
        layout = flat.layout
        for kind, model in classifiers.items():
            path = directory / f"{backbone_name}.{kind}.pt"
            torch.save({
                "backbone": backbone.checkpoint,
                "classifier": kind,
                "split_identity": manifest.identity,
                "input_dim": fit_features.embeddings.shape[1],
                "parent_ids": layout.superclasses.to_official,
                "leaf_ids": layout.subclasses.to_official,
                "parent_by_child": layout.parent_by_child,
                "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
            }, path)
            restored = load_classifier_checkpoint(
                path, layout, split_identity=manifest.identity, device=config.device,
            )
            torch.testing.assert_close(restored.state_dict(), model.state_dict(), rtol=0, atol=0)
            classifiers[kind] = restored

    if conditions is None:
        conditions = [
            (coverage, seed)
            for coverage in COVERAGES
            for seed in ((None,) if coverage == 1.0 else dict.fromkeys(config.mask_seeds))
        ]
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
                for metrics, routing, child_scores, predictions in evaluate_condition(
                    classifier(validation), classifier(evaluation), evaluation_records, kind
                ):
                    if not all(isfinite(value) for value in metrics.values() if isinstance(value, float)):
                        raise ValueError(f"Nonfinite metrics for {backbone.checkpoint} {kind}")
                    rows.append({**condition, **metrics})
                    if prediction_rows is not None:
                        prediction_rows.extend(_prediction_rows(
                            {**condition, "score": metrics["score"], "scope": metrics["scope"]},
                            evaluation_rows, routing, child_scores, predictions,
                        ))
    return rows


def _prediction_rows(condition, evaluation_rows, routing, child_scores, predictions):
    if predictions.parent_ids is None or predictions.leaf_ids is None:
        raise ValueError("Exporting smoke predictions requires fitted validation gates")
    for row, parent_score, child_score, parent_id, leaf_id in zip(
        evaluation_rows, routing.parent_score.tolist(), child_scores.tolist(),
        predictions.parent_ids.tolist(), predictions.leaf_ids.tolist(), strict=True,
    ):
        if not (isfinite(parent_score) and isfinite(child_score)):
            raise ValueError(f"Nonfinite novelty score for {row.image.image_id}")
        yield {
            **condition,
            "image_partition": row.image.partition,
            "image_filename": row.image.filename,
            "cohort": row.cohort,
            "true_parent_id": row.image.superclass_index,
            "true_leaf_id": row.image.subclass_index,
            "parent_score": parent_score,
            "child_score": child_score,
            "predicted_parent_id": parent_id,
            "predicted_leaf_id": leaf_id,
        }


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


def run_research_smoke(config: RunConfig, split_index: int) -> Path:
    """Run both pretrained backbones on a capped subclass split and two views."""
    if config.data_root is None or config.checkpoints is None:
        raise ValueError("The course smoke test requires a course release and checkpoints")
    started = perf_counter()
    device = require_device(config.device)
    cuda = device.type == "cuda"
    driver = None
    if cuda:
        driver = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True, timeout=10,
        ).splitlines()[0].strip()
    conditions = ((1.0, None), (0.5, config.mask_seeds[0]))
    output = config.output_root / "smoke" / f"research-child-{split_index}"
    config = replace(config, output_root=output, mask_seeds=(config.mask_seeds[0],))
    result_rows, prediction_rows, backbone_stats = [], [], []

    with open_course_data(config.data_root, include_test=False) as course:
        source = next(
            manifest for manifest in build_course_splits(course, split_seed=config.split_seed)
            if manifest.profile == "research-child" and manifest.split_index == split_index
        )
        manifest = _smoke_manifest(source)
        dataset = f"course-train:{course.image_revision(row.image for row in manifest.rows)}"
        config.write_resolved(output)
        manifest_path = manifest.write(output / "manifests")
        for load in (load_supervised_vit, load_clip):
            backbone_started = perf_counter()
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            decoded_images = 0

            def read_image(record):
                nonlocal decoded_images
                decoded_images += 1
                return course.read_image(record)

            backbone = load(config.checkpoints, config.device)
            zero_shot = None
            if load is load_clip:
                zero_shot = CLIPZeroShot.from_split(
                    backbone, course.hierarchy, manifest, model_name=config.checkpoints.clip_model,
                    prompt_template=config.prompt_template,
                )
            result_rows.extend(_run_learned_heads(
                config, course.hierarchy, manifest, read_image, backbone, dataset=dataset,
                head_epochs=SMOKE_HEAD_EPOCHS, conditions=conditions, zero_shot=zero_shot,
                prediction_rows=prediction_rows,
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
            print(f"Completed {backbone.checkpoint} ({decoded_images} JPEG decodes)", flush=True)
            del backbone, zero_shot
            if cuda:
                torch.cuda.empty_cache()

    _write_csv(output / "results.csv", result_rows)
    _write_csv(output / "predictions.csv", prediction_rows)
    role_counts = Counter(row.role for row in manifest.rows)
    _write_json(output / "run_metadata.json", {
        "profile": config.profile,
        "split": manifest.name,
        "split_identity": manifest.identity,
        "source_split_identity": source.identity,
        "dataset_revision": dataset,
        "manifest": str(manifest_path.relative_to(output)),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if cuda else device.type,
        "driver": driver,
        "torch_version": torch.__version__,
        "torchvision_version": version("torchvision"),
        "open_clip_torch_version": version("open-clip-torch"),
        "cuda_runtime": torch.version.cuda if cuda else None,
        "feature_batch_size": config.feature_batch_size,
        "head_batch_size": 256,
        "head_epochs": SMOKE_HEAD_EPOCHS,
        "head_seed": config.head_seed,
        "fit_images": role_counts["fit"],
        "known_val_images": role_counts["known_val"],
        "eval_images": role_counts["eval"],
        "result_rows": len(result_rows),
        "prediction_rows": len(prediction_rows),
        "conditions": [{"coverage": coverage, "mask_seed": seed} for coverage, seed in conditions],
        "backbones": backbone_stats,
        "runtime_seconds": perf_counter() - started,
    })
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit-data", "mock", "research-child"))
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--split", type=int, choices=range(3))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "research-child":
        if not args.smoke or args.split is None:
            parser.error("research-child requires --split and --smoke")
        config = load_config(args.config, profile=args.command)
        output = run_research_smoke(config, args.split)
        print(f"Smoke results written to {output}")
        return 0
    if args.smoke or args.split is not None:
        parser.error("--split and --smoke require research-child")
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
