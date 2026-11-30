# Course-Only Open-Set Classification Implementation Plan

**Goal** Build a reproducible course research pipeline for subclass silent-failure experiments, superclass novelty evaluation, and full-view archive predictions.

**Architecture** Use the same masking, scoring, threshold, routing, and metric code in a small CPU mock test and the course runs. Train classification heads on cached full-view features from frozen backbones. Keep labeled research, proxy probability calibration, and unlabeled archive inference as distinct run profiles.

**Tech stack** Python, PyTorch, torchvision, OpenCLIP, Pillow, NumPy, scikit-learn, PyYAML, and pytest. The Python 3.12 environment is pinned in `uv.lock`.

**Design sources** The general [Project Handout](<../Project Handout.pdf>) governs grading and submission. The [research intent](intents.md) records the project’s evaluation criteria, and the [data reference](../NNDL_Multi-label_Classification_Competition.pdf) describes the released image task and label spaces. See also the [implementation conventions](CLAUDE.md) and [pipeline diagram](architecture.html).

## Work order

Tasks 1–13 are complete. The shared runner passed the CPU mock and T4 smoke test, ran the subclass grid and superclass rotations, fit proxy calibrators, and generated validated archive CSVs. Task 14 packages the labeled results, report, and reproducibility code.

| Order | Deliverable | Completion check |
| --- | --- | --- |
| 1–3 | Project setup, data reader, and split manifests | The course archive, labels, and split counts reconcile |
| 4–7 | Masks, features, classifiers, decisions, and metrics | Deterministic unit tests cover every classifier and decision path |
| 8–9 | CPU mock test and limited real-data smoke test | Shared runner completes both checks before the full grid |
| 10–11 | Subclass research and superclass rotations | Paired results and cohort counts support the planned comparisons |
| 12–13 | Proxy calibration and full-view archive inference | Held-out proxy reliability, archive-aligned hard labels, and two normalized probability vectors per archive image |
| 14 | Analysis and reproducibility package | Every report figure traces to saved outputs and a run manifest |

The `src.run` CLI supports `audit-data`, `mock`, `research-child --split N --smoke`, `research-child --all-splits`, `research-parent --all-splits`, `competition-dev`, and `competition`. The last two command names identify the data-release workflows for proxy calibration and local archive inference.

## Constraints and defaults

- **Research cohorts.** A has a seen superclass and subclass, B has a seen superclass and held-out subclass, and C has a held-out superclass and its descendants. Seen and unseen status is relative to the run's training hierarchy.
- **Data roles.** Local research and permitted probability development use labeled course training images. The unlabeled course test set is reserved for final inference. Use `(source partition, filename)` as the stable image ID because filenames repeat across archives. Keep `description` as metadata.
- **Training.** Freeze both backbones in evaluation mode. Fit linear and hierarchical heads at 100% coverage only. Train one set of heads per training split and backbone, then reuse them across coverages, mask seeds, child scopes, and scores. CLIP zero-shot uses prompts for known subclasses.
- **Masking.** Resize RGB images to 224×224, apply a nested 14×14 patch mask, and normalize for the backbone. Use 25%, 50%, and 100% visibility. The first two have paired seeds. Full view is seed-independent.
- **Calibration.** Each hard gate uses the `ceil(0.95 × n)`-th smallest score on matched known validation. Equality passes. Probability calibration uses separate, out-of-fit proxy scores at full coverage. A branch or metric with no required support is unavailable.
- **Run defaults.** The course preset fixes split seed `4776`, head seed `4777`, and mask seeds `[11, 22, 33]`. Task 4 uses a shared 50% gray fill. Course inference targets CUDA on a Compute Engine T4, with 16 images per feature batch initially. Record the resolved configuration and frozen manifest identity for each run. [Compute Engine setup and preflight](docs/gcloud-t4.md)

## Task 1. Scaffold the project and pin run configuration

**Files** `pyproject.toml`, `configs/mock.yaml`, `configs/course.yaml`, `src/config.py`, `tests/test_config.py`. Record the resolved environment with the project's dependency lock or an equivalent reproducible version file.

- [x] Declare dependencies, the `src` package, and test configuration. Set up CPU execution for the mock and a configurable CPU, CUDA, or MPS device for pretrained inference.
- [x] Define config fields for data root, output root, device, checkpoints, prompt template, split and training seeds, ordered mask seeds, coverage, score, scope, and profile. Validate unknown profile names and unsupported coverage values at startup.
- [x] Use profiles `mock`, `research-child`, `research-parent`, `competition-dev`, and `competition`. Provide `RunConfig.write_resolved(run_dir)` for Task 8's runner to save the resolved config alongside every run output. Use `None` as the effective seed at 100% coverage.
- [x] Verify `python -m pytest tests/test_config.py -q` on CPU and log the resolved dependency versions.

Install the Python 3.12 environment with `uv sync --locked` and run the tests with `uv run --locked python -m pytest tests/test_config.py -q`. The resolved versions are recorded in `uv.lock`. Verification used CPython 3.12.10 on macOS arm64.

## Task 2. Implement and audit the course data reader

**Files** `src/data/course.py`, `tests/test_course_data.py`. **Produces** a course hierarchy and iterable image records keyed by source partition and filename.

- [x] Read `train_data.csv`, `superclass_mapping.csv`, and `subclass_mapping.csv` with a CSV parser. Use `image`, `superclass_index`, and `subclass_index` for labeled records. Use the `(subclass_index, superclass_index)` pairs to derive the unique parent map and the mapping CSVs to recover names and official IDs.
- [x] Use the released archive manifests as the image inventory. Load JPEG members under `train_images/` and `test_images/`. Support the corresponding extracted directories when their inventories match. Ignore archive metadata entries. Decode to RGB and verify each training record joins exactly once.
- [x] Expose test records with absent targets. Keep label IDs 0–2 and 0–86 as the complete known training spaces. Reserve course IDs 3 and 87 for novel outputs. Remap noncontiguous IDs to dense model indices inside each run and retain the inverse maps.
- [x] Test duplicate keys, ambiguous leaf-to-parent joins, repeated basenames in different source partitions, and withheld targets. Audit 6,288 labeled train images, 11,180 test JPEGs, 3 known parents, 87 known leaves, and 29 leaves per parent. Use the example prediction CSV only to identify its hard-label columns and audit its ID mismatch.
- [x] Verify `python -m pytest tests/test_course_data.py -q`. Provide the read-only `audit_course_data(root)` function for Task 8's `python -m src.run audit-data --config configs/course.yaml` entry point.

Use `with open_course_data(data_root) as course` to access the hierarchy, records, and RGB decoder. The release audit decoded all 17,468 images from both storage paths and found identical 64×64 RGB pixels. The prediction example includes all archive test IDs and 1,197 extra IDs.

## Task 3. Freeze research, proxy, and archive split manifests

**Files** `src/data/splits.py`, `configs/course.yaml`, `tests/test_splits.py`. **Produces** manifest records with image ID, role, original labels, cohort where applicable, known leaf and parent IDs, and a split identity hash.

- [x] Within each original subclass, sort source training images by SHA-256 of `4776:course:train:<filename>`, breaking ties by filename. For a subclass with `n` images, set aside the first `floor(n/10)` as the known-validation pool and the next `floor(n/10)` as the labeled evaluation pool. Use the rest as the fitting pool. Fix membership before training.
- [x] Sort each parent's subclass IDs by SHA-256 of `4776:<parent_id>:<subclass_id>`, breaking ties by numeric ID. Take successive disjoint pairs from that order for three subclass holdouts. For each split, use all images of held-out leaves as B. Use the three pools for fit, known validation, and A within retained leaves. All three superclasses remain known.

  | Subclass split | Bird held out | Dog held out | Reptile held out | Fit | Known val | A | B |
  | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | 0 | 75, 30 | 79, 9 | 50, 63 | 4,672 | 558 | 558 | 500 |
  | 1 | 14, 26 | 77, 49 | 34, 76 | 4,754 | 568 | 568 | 398 |
  | 2 | 16, 24 | 12, 7 | 3, 33 | 4,754 | 567 | 567 | 400 |

- [x] Build three superclass rotations. Use every image of the held-out parent as C. Apply subclass split 0's leaf holdouts to the other two parents, giving local A and B negatives for parent AUROC. Keep held-out parents and leaves outside head fit, threshold validation, and prompts.

  | Held-out superclass | Fit | Known val | A | B | C |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Bird | 3,352 | 393 | 393 | 300 | 1,850 |
  | Dog | 3,058 | 372 | 372 | 402 | 2,084 |
  | Reptile | 2,934 | 351 | 351 | 298 | 2,354 |

- [x] Build a separate full-hierarchy fit manifest with all 87 known leaves. Combine the fitting and labeled evaluation pools for 5,682 head-fit images and reserve 606 known-validation images. Keep every unlabeled archive image outside all labeled pools.
- [x] Build separate proxy manifests from the full labeled training pool. In fold `i` (0–2), hold out parent `i` and the leaves from subclass split `i` under each retained parent. Fit proxy heads only on the fitting pool for retained labels. Score the labeled evaluation pool at full view. Assign its zero-based row rank `j` within each subclass `c` to fold `(j + c) % 3`. Each score image appears in one fold, and each subclass appears as a B positive in at most one fold. The `(A, B, C)` counts are `(129, 10, 67)`, `(125, 8, 67)`, and `(117, 9, 74)` for folds 0–2. Across folds, the `(A, B)` support is `(111, 7)` for bird, `(120, 7)` for dog, and `(140, 13)` for reptile.
- [x] Verify `python -m pytest tests/test_splits.py -q`. Check deterministic membership after input reordering, all counts above, disjoint proxy score IDs and B subclass identities across folds, disjoint image roles per run, nonempty known validation, exclusion of novel classes from fit and prompt lists, and two known parents per superclass rotation or proxy. Keep fitted artifacts and manifests isolated by split.

Build the ten manifests with `build_course_splits(course, split_seed=config.split_seed)`. Save each with `manifest.write(config.output_root / "manifests")`. The generated JSON filenames include the split identity hash. The configured seed reproduced all counts above on the local release.

## Task 4. Build nested masks, frozen backbones, and feature caching

**Files** `src/masking.py`, `src/backbones.py`, `src/features.py`, `tests/test_masking.py`, `tests/test_features.py`. **Consumes** course or mock image records. **Produces** keyed embeddings reused by all downstream runs.

- [x] Resize deterministically to 224×224 with shared bicubic interpolation. Seed a local generator from a stable digest of the source image ID and mask seed. Take the first 49, 98, or 196 patch indices from one permutation. Fill the hidden patches before backbone-specific normalization. Test subset nesting, repeatable masks across row order and processes, identical masks for compared models, and full-view image identity across seeds.
- [x] Wrap supervised torchvision ViT-B/16 with `IMAGENET1K_V1` and OpenCLIP ViT-B/16 with `pretrained="openai"`. Return supervised CLS embeddings and projected, L2-normalized CLIP embeddings. Freeze parameters, keep buffers fixed in evaluation mode, extract under inference mode, and materialize ordinary cached tensors for head training.
- [x] Cache embeddings by dataset revision, manifest identity, partition role, ordered image IDs, backbone checkpoint, device, preprocessing, coverage, and effective mask seed. Store ordered IDs with the CPU embeddings. Cache known fit features only at full coverage, and cache full-view calibration and evaluation features once per partition, independent of mask seed.
- [x] Verify `python -m pytest tests/test_masking.py tests/test_features.py -q` with lightweight models. Check that gradients reach the heads while backbone parameters and buffers stay fixed. Check that input-changing keys miss the cache. Task 9 exercises the pretrained checkpoints.

Use `extract_features` with the ordered image records for one partition, the course reader or mock image loader, and a frozen backbone. The returned `FeatureBatch` pairs ordered IDs with CPU embeddings. Pass the manifest identity and a stable identifier for the dataset revision.

## Task 5. Fit classifiers and expose consistent known-class distributions

**Files** `src/heads.py`, `tests/test_heads.py`. **Produces** parent probabilities `p_K(s|x)`, leaf probabilities `p_K(c|x)`, conditional leaf probabilities `p_K(c|s,x)`, and source logits for energy.

- [x] Implement a flat linear leaf head and a hierarchical head with one parent softmax and one conditional softmax per known parent. Use leaf CE for flat training and superclass CE plus true-parent conditional subclass CE for hierarchical training. Average the child loss over examples. Optimize head weights only. Use seeded initialization and batch order with AdamW, learning rate `1e-3`, weight decay `1e-4`, batch size 256, and 20 epochs by default. Use smaller limits in smoke runs.
- [x] For CLIP zero-shot, use `a photo of a {label}` with the first displayed alias from the course subclass mapping. Encode only known subclasses for the active split. Use checkpoint-scaled cosine logits and reuse the text embeddings for that split.
- [x] In flat and CLIP zero-shot, sum joint leaf probabilities to derive the superclass distribution. Compute within-parent probabilities with a restricted softmax on the source logits. For the hierarchy, multiply parent probabilities by conditional probabilities for the joint leaf distribution. Tie-break by numeric class ID.
- [x] Verify `python -m pytest tests/test_heads.py -q`. Test loss gradients in the true child block, dense ID remapping, parameter updates restricted to heads, probability normalization, and a case where the highest single leaf belongs to a different parent than the top parent marginal.

Call `fit_heads` once per backbone and split using cached fit features. Move cached evaluation embeddings onto the learned head’s device before scoring. Build `CLIPZeroShot.from_split` once per CLIP split and reuse it across evaluation conditions. Each classifier returns a `ClassifierOutput` with the class layout, parent and leaf probabilities, within-parent conditional probabilities, and raw logits for Task 6.

## Task 6. Implement scores, thresholds, and parent-first decisions

**Files** `src/scores.py`, `src/calibrate.py`, `tests/test_scores.py`, `tests/test_thresholds.py`. **Produces** raw novelty scores per image, each fitted threshold, attained known-validation acceptance, and consistent hard predictions.

- [x] Route using the highest known superclass probability `ŝ_K`. Compute parent MSP as `1 − max_s p_K(s|x)`. Compute child MSP from global leaf probabilities or within-parent conditional probabilities. For energy at temperature 1, use `−logsumexp` on the same prepared vector globally and after restricting to the selected parent. Pass the classifier kind explicitly and prepare logits using the flat and hierarchical centering conventions in `CLAUDE.md`, with native scaled cosine logits for CLIP zero-shot.
- [x] Compute raw child scores for every input example before either gate. Reuse parent routing across child scores and scopes and fit each child threshold independently. Use known validation scores at the matching configuration. Set `k = ceil(0.95 × n)` and accept `u ≤ τ`, including ties. Share parent thresholds across child scores and scopes for the same split, backbone, classifier, coverage, and effective mask seed.
- [x] Decode parent rejection as `(U_S, U_C)`. Decode child rejection under an accepted parent as `(ŝ_K, U_C)`. Otherwise select the highest-probability child in `ŝ_K`. A missing validation set yields an unavailable threshold and unavailable outputs that depend on it.
- [x] Implement the pure probability composition function in `src/calibrate.py` using the equations in `CLAUDE.md`. Accept already computed `q_S` and branchwise `q_C` so the mock can check the formulas before probability calibrator fitting is implemented.
- [x] Verify `python -m pytest tests/test_scores.py tests/test_thresholds.py -q`. Include 95 of 100 distinct scores, ties, disjoint gate rejections, degenerate one-class MSP, matched scope routing, logit offset invariance, all three output cases, and normalized probability composition. Confirm that global scoring can differ from the routed hard prediction.

Use `route_parent` once for each known-validation or evaluation classifier output. Use `score_children` for each score method and select either scope with the same routing. Fit a single parent threshold per matching configuration and a child threshold per score and scope. `decode_predictions` returns official IDs and independent acceptance masks. `compose_probabilities` returns active known IDs plus the novel ID at each level in numeric order.

## Task 7. Implement metric and result contracts

**Files** `src/metrics.py`, `tests/test_metrics.py`. **Produces** labeled research metrics and testable accuracy and cross-entropy calculations when targets are available.

- [x] Compute child SFR as B's acceptance under the child threshold before parent rejection. Compute child AUROC with B positives and A negatives using raw scores. Compute superclass SFR as C's acceptance under the parent threshold and superclass AUROC with C positives and pooled A+B negatives.
- [x] Report cohort counts. Report parent accuracy separately on A and B and routed child accuracy on A before rejection. Report attained known-validation acceptance per gate and joint acceptance on A. Emit `None` for a metric whose required labels, thresholds, or cohorts are absent.
- [x] Verify the project metric semantics with labeled fixtures. Superclass seen is A+B and unseen is C. Subclass seen is A and unseen is B+C. Compute overall, seen, and unseen accuracy per level, plus mean categorical cross-entropy from the true-label probabilities. Carry the decoder identity with accuracy.
- [x] Verify `python -m pytest tests/test_metrics.py -q`. Test AUROC ties, zero-support groups, and a B example rejected by the parent whose child score still counts for child SFR.

Pass evaluation records in classifier row order to `research_metrics` and `competition_metrics`. The latter uses declared probability column IDs to compute local mean categorical cross-entropy. A zero true-label probability yields infinite loss. Withheld test targets leave local evaluation metrics unavailable.

## Task 8. Connect the runner and pass the small mock test

**Files** `src/run.py`, `src/data/mock.py`, `configs/mock.yaml`, `tests/test_mock_pipeline.py`, and `tests/fixtures/mock_course.py`. **Produces** the first end-to-end run on CPU.

- [x] Build a deterministic in-memory RGB fixture with two known parents, two known subclasses per known parent, one unseen child label under a known parent, and one unseen parent with its own child. Supply 8 fit, 20 known-validation, and 4 A, 2 B, and 2 C evaluation images. Use a lightweight deterministic feature function and tiny learned heads. Provide crafted score and probability cases to verify each route independently of classification quality.
- [x] Connect data, masks, cached features, heads, threshold calibration, hard decisions, and metrics through the same functions the course profiles will use. Pass the configured device and feature batch size through to the backbone and feature extractor. Run the mock through global and within-parent scoring at 25%, 50%, and 100% coverage. Include a full-view probability bookkeeping fixture with normalized vectors and both routes into the novel subclass bucket.
- [x] Add `python -m src.run audit-data --config configs/course.yaml` and `python -m src.run mock --config configs/mock.yaml`. Write run metadata and one result record per configuration to a configurable output directory. Include split, model, score, scope, coverage, effective seed, thresholds, acceptance, support, and metric values where applicable.
- [x] Verify the two commands and `python -m pytest -q`. For the mock, assert one full-view result per model/score/scope, deterministic repeat runs, and completion without checkpoint downloads or reads from the course release.

The default mock writes 56 rows to `results/mock/results.csv`, including eight seed-independent full-view rows. The same output directory holds the resolved config, split manifest, run metadata, feature caches, and `probability_check.json`. Set `output_root` in the mock config to choose a different directory.

## Task 9. Run a small real course-data smoke test

**Files** `src/run.py`, `src/data/course.py`, `configs/course.yaml`, and `tests/test_research_smoke.py`. **Depends on** Task 8 passing.

- [x] Expose `python -m src.run research-child --config configs/course.yaml --split 0 --smoke`. Select at most two images per subclass per role after assigning roles. Include all three known parents and keep a nonempty known validation set. Use short head training and one mask seed. Store smoke outputs apart from research results.
- [x] Exercise both pretrained wrappers, four trained-head setups and CLIP zero-shot. Run one matched full-view and one masked condition through feature extraction and scoring. Confirm cache reuse, stable IDs, finite embeddings/metrics, and reloadable checkpoints and predictions.
- [x] Run the [synthetic T4 checkpoint preflight](docs/gcloud-t4.md) with the configured feature batch size. Both pretrained backbones passed at batch size 16 over `gcloud` SSH.
- [x] Verify the real-image smoke command on the T4. Record the device, driver, resolved weight versions, batch sizes, peak CUDA memory, and runtime. Use this run to verify real integration and size the full grid.

Split 0 produced 40 result rows and 6,960 predictions under `results/course/smoke/research-child-0/`. The first pass took 36.7 seconds and the cached pass took 8.2 seconds. [T4 verification and grid sizing](docs/gcloud-t4.md#run-the-real-image-smoke-test)

## Task 10. Run the primary course subclass experiments

**Command** `python -m src.run research-child --config configs/course.yaml --all-splits`.

- [x] Run the full paired grid on the three subclass holdouts. Use both trained heads on both backbones and CLIP zero-shot. For each setup evaluate MSP and energy across global and within-parent scopes. Evaluate both masked coverages at all three fixed seeds, and full view once.
- [x] Save 140 result rows per split, totaling 420 rows with the configured seeds. Reconcile five setups × four score/scope pairs × `(2 × 3 + 1)` coverage/seed conditions. Confirm identical A/B membership and paired masks across comparisons and no score re-fit on A/B.
- [x] Save per-image raw scores, `ŝ_K`, truth cohort, and row IDs sufficient to recompute aggregate results. Compare RQ1 by coverage with full view as the common reference. Compare RQ2 within each matched split, model, score, coverage, and seed. Record attained known-validation rates and qualify SFR comparisons when rates differ. Report AUROC as complementary ranking evidence.

All 420 result rows were reconstructed from 418,740 evaluation and 237,020 known-validation score rows. The verified outputs, coverage and scope pair tables, and analysis are under `results/course/research-child/`. Run `python -m src.subclass_report results/course/research-child` to repeat the verification and regenerate the report.

## Task 11. Run the course superclass rotations

**Command** `python -m src.run research-parent --config configs/course.yaml --all-splits`.

- [x] Run the five classifier setups at full view for each of the three whole-parent holdouts. Fit the parent MSP threshold on that rotation's known validation. Score C versus A+B and report C SFR, AUROC, A/B closed-set routing accuracy, and support. Reconcile 15 parent-only result rows.
- [x] Verify that only the two retained parents participate in each classifier and that no descendant of the held-out parent appears in training or prompts. Keep this result table separate from the subclass grid. Use the full-pool folds in Task 12 for probability calibration. An extra whole-parent holdout inside this rotation would leave one known parent and constant MSP.

All 15 rows in `results/course/research-parent/results.csv` reconcile with 42,020 evaluation and 5,580 known-validation score rows. The saved fit cache IDs and CLIP text embeddings match the two retained parents and 54 retained subclasses in each rotation. The subclass grid remains under `results/course/research-child/`.

## Task 12. Fit and validate proxy probability calibration

**Files** `src/calibrate.py`, `src/competition_dev.py`, `src/proxy_calibration.py`, `src/run.py`, and `tests/test_probabilities.py`. **Command** `python -m src.run competition-dev --config configs/course.yaml`. The run uses local unknown-class validation folds from the labeled training release.

- [x] Score the three full-pool proxy folds from Task 3 using fold-specific heads and prompt lists. Use `C` as positive for parent calibration and `A+B` as negative. Use `B` as positive for child calibration and `A` as negative. Within-parent child scoring uses the true retained parent for development rows and each candidate parent for inference. Global child scoring can reuse the same raw score across candidate branches.
- [x] Fit a regularized logistic calibrator per classifier setup for the parent score. With 27 novel-child positives, use one pooled child calibrator per setup, score, and scope across all retained parents as the primary estimate. Apply that calibrator to the appropriate score for each candidate branch. Mark dependent outputs as unavailable if either calibrator lacks a required outcome.
- [x] Evaluate proxy reliability by fitting on the other two folds and scoring the held-out fold, then refit calibrators on all permitted proxy scores. Save fold membership, score ranges, calibrator settings, estimated probabilities, and reliability results. Report seen-child and novel-child support by true retained parent for each held-out fold and for the pooled fit. Record that the proxy models route among two parents and the final model routes among three, which can shift score distributions.
- [x] Pass fitted probabilities into the composition function from Task 6. Preserve an internal numeric class order with novel IDs 3 and 87. Check finite, nonnegative, normalized probabilities, with the novel subclass probability at least as large as the novel superclass probability. Handle independent marginal argmax and the parent-first hard decoder according to their own definitions.
- [x] Verify `python -m pytest tests/test_probabilities.py -q`. Include the all-known and all-novel boundaries, shared child calibration across candidate parents for both scopes, support reporting by true parent, missing outcomes, and a case where the two decoding methods disagree.

The T4 run scored 606 training images and saved five pooled parent calibrators, 20 pooled child calibrators, their held-out fits, and 12,120 composed probability pairs under `results/course/competition-dev/`. The pooled seen/novel child support is 111/7 for bird, 120/7 for dog, and 140/13 for reptile. Task 13 can load the pooled `calibrator` entries from `calibrators.json`.

## Task 13. Run full-view archive inference and verify the local CSVs

**Files** `src/competition.py`, `src/competition_selection.py`, `src/run.py`, and `tests/test_competition.py`. **Command** `python -m src.run competition --config configs/course.yaml`.

- [x] Select the final setup from labeled research and held-out proxy evidence, then fit the complete known hierarchy and reserve known validation for full-view thresholds. Apply the pooled calibrators and parent-first decoder to every archive image.
- [x] Write per-image hard labels and numeric-order 4-entry and 88-entry probability vectors as local CSVs. Verify exactly 11,180 ordered unique archive IDs, legal and consistent hard labels, and finite normalized probabilities. Use `image,superclass_index,subclass_index` for hard labels. The example CSV's additional 1,197 IDs are outside the archive.
- [x] Keep measured project accuracy and cross-entropy on labeled held-out proxy examples. Record the evidence and decision rule in `model_selection.json`. The unlabeled archive CSVs document predictions.
- [x] Verify `python -m pytest tests/test_competition.py -q` on the local inference path, including ID mismatch, missing probability support, class ordering, and numerical validation.

The Tesla T4 run selected flat ViT-B/16 with within-parent energy from 20 candidates. Both gates accepted 576 of 606 reserved validation images. The two plain CSVs are `results/course/competition/predictions.csv` and `results/course/competition/probabilities.csv`.

## Task 14. Analyze results and package reproducibility

**Files** `notebooks/` or a small analysis script, `results/`, and the final report source and PDF.

- [ ] Plot SFR versus coverage and paired global/within-parent SFR differences across splits and mask seeds. Show AUROC and attained known validation acceptance. Keep the one full-view result per condition when summarizing across seeds. Present superclass rotations and labeled proxy accuracy and cross-entropy as additional results.
- [ ] Retain experiment configs, dependency versions, seeds, manifest hashes, threshold and calibrator outputs, and run commands. Explain the course-only design with a mock verification step, the limitations of occlusion and proxy-to-final calibration, and any known overlap between held-out labels and pretraining.
- [ ] Prepare the NeurIPS-format final PDF for Gradescope. Follow the recommended 4–6 pages plus references and include methods, equations or an algorithm box, experiments, limitations, and individual contributions. Include reproducibility code with the report package. Verify that each reported number traces to its source run record and that the environment can reproduce the mock and a selected labeled result.
