# More Evidence, More Confidently Wrong? Silent Failures on Unseen Subclasses

Columbia NNDL final project (Sally Go, Yechan Jeon).

## Overview

**Task.** Each image gets a superclass (bird, dog, reptile) and a subclass (e.g. hawk). Test images can come from a seen subclass, an unseen subclass of a seen superclass, or an unseen superclass. A *silent failure* happens when an image from an unseen subclass passes the novelty gate and receives a confident known-subclass label. We use frozen supervised ViT-B/16 and CLIP ViT-B/16 backbones with flat, hierarchical and CLIP zero-shot classifiers. Novelty is scored with MSP or energy, and thresholds are set to accept 95% of known validation images.

**Research questions and main findings.**

- **RQ1. Does seeing more of an image make silent failures more likely?** Coverage was varied by nested patch occlusion at ρ ∈ {0.25, 0.5, 1.0}. Silent failures fell rather than rose as coverage increased. Averaged over all setups (global scope), SFR changed by −19.8 percentage points (95% CI [−20.9, −18.7]) from ρ = 0.25 to 1.0.
- **RQ2. Does scoring novelty within the predicted superclass reduce silent failures compared with global scoring?** It did not. At full view, within-superclass scoring raised SFR by 0.8 points (95% CI [0.6, 1.1]) and lowered AUROC by 0.012 on average.

The design and its commitments are in [intents.md](intents.md), the implementation conventions in [CLAUDE.md](CLAUDE.md), the task checklist in [tasks.md](tasks.md), and the pipeline diagram in [architecture.html](architecture.html). Figure captions and limitations are in [results/figures/captions.md](results/figures/captions.md).

## Setup

The project needs Python 3.12 and [uv](https://docs.astral.sh/uv/). Dependency versions are pinned in `uv.lock`.

```bash
uv sync --locked
uv run --locked python -m pytest -q        # about 1 minute on CPU
```

The course experiments read the released course files from `data/` at the repository root: `train_data.csv`, `superclass_mapping.csv`, `subclass_mapping.csv` and the train and test image archives. `configs/course.yaml` resolves `data_root: ../data` relative to `configs/`. The data is not committed.

## Reproducing the experiments

The commands below are the ones used for the reported results. The GPU steps ran on a Google Compute Engine VM with one NVIDIA T4, using `device: cuda` and `feature_batch_size: 16` from `configs/course.yaml`. VM setup and the verification records are in [docs/gcloud-t4.md](docs/gcloud-t4.md). Runtimes come from the recorded T4 runs. The subclass grid entry is the estimate given in the T4 docs, because its total wall time was not recorded.

| Step | Command | Hardware | Runtime |
|---|---|---|---|
| CPU pipeline check on the synthetic fixture | `uv run --locked python -m src.run mock --config configs/mock.yaml` | CPU | short |
| Course data inventory | `uv run --locked python -m src.run audit-data --config configs/course.yaml` | CPU | short |
| Backbone preflight | `uv run --locked python -m src.t4_preflight --config configs/course.yaml` | GPU | short |
| Real-image smoke test (split 0) | `uv run --locked --no-dev python -m src.run research-child --config configs/course.yaml --split 0 --smoke` | GPU | 37 s uncached |
| Subclass grid, RQ1 and RQ2 (3 splits, 420 rows) | `uv run --locked --no-dev python -m src.run research-child --config configs/course.yaml --all-splits` | GPU | roughly 27 min of feature extraction plus head training and scoring |
| Verify the grid and write paired comparisons | `python -m src.subclass_report results/course/research-child` | CPU | short |
| Whole-superclass rotations (15 rows) | `uv run --locked --no-dev python -m src.run research-parent --config configs/course.yaml --all-splits` | GPU | 9 min |
| Proxy probability calibration | `uv run --locked --no-dev python -m src.run competition-dev --config configs/course.yaml` | GPU | 6 min |
| Final archive predictions | `uv run --locked --no-dev python -m src.run competition --config configs/course.yaml` | GPU | 3 min with fit and validation caches present |

Seeds are fixed in `configs/course.yaml`: split seed 4776, head seed 4777 and mask seeds 11, 22, 33. `src.subclass_report` reads the split manifests that the grid run writes under `results/course/manifests/`, so run it on the machine that produced the grid. Those manifests and the feature caches are not committed.

## Reproducing the figures and tables

The committed results are `results/course/research-child/` and `results/course/research-parent/`, each with `results.csv` and per-image `scores.csv.gz`. They are enough to rebuild every figure and table on a CPU, with no course data, GPU or feature caches.

```bash
# 1. Check that every saved summary row is reproduced from the per-image scores (about 30 s)
uv run python -m analysis.consistency --results results/course

# 2. Regenerate all figures, tables and captions (about 40 s)
uv run python -m analysis.plots --results results/course

# Optional: show subclass names instead of numeric IDs
uv run python -m analysis.plots --results results/course --subclass-names data/subclass_mapping.csv
```

| Output | Contents |
|---|---|
| `results/figures/fig_rq1_coverage.{pdf,png}` | Child SFR and known-subclass accuracy versus coverage |
| `results/figures/fig_rq2_scope.{pdf,png}` | Global versus within-superclass AUROC and SFR at full view |
| `results/figures/fig_novel_subclass.{pdf,png}` | SFR for each held-out subclass under the final archive setup |
| `results/figures/fig_unseen_superclass.{pdf,png}` | Superclass SFR and AUROC per held-out superclass |
| `results/figures/captions.md` | Draft captions with key numbers and a limitations note |
| `results/tables/main_results.tex`, `coverage_results.tex` | Booktabs tables |
| `results/tables/bootstrap_estimates.csv` | Every plotted estimate with its 95% interval and per-split range |

The intervals come from a paired image-level bootstrap with 2,000 resamples and seed 4778. Evaluation images are resampled within each split, stratified into known and novel images, and the same draws are reused for every condition in that split. Thresholds stay at their saved values, and means are taken across the three splits. Use `--resamples` and `--seed` to change these settings.

## Repository layout

```
analysis/   report figures, tables, captions, bootstrap and the consistency check (CPU, saved results only)
audit/      independent reproduction checks of the data, research grid and archive outputs
configs/    mock and course presets with checkpoints, seeds and device settings
docs/       Compute Engine T4 setup, preflight and run records
results/    committed research results, the final checkpoint, report figures and tables
src/        pipeline: data, splits, masking, frozen backbones, heads, scores, calibration, metrics and runner
tests/      unit and pipeline tests, including synthetic fixtures
```

## Contributions

- **Sally Go:** _to be completed_
- **Yechan Jeon:** _to be completed_
