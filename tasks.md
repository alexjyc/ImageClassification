# Course-Only Open-Set Classification Implementation Plan

**Goal** Build a reproducible course-data pipeline for subclass silent-failure experiments, superclass novelty evaluation, and full-view competition predictions.

**Architecture** Use the same masking, scoring, threshold, routing, and metric code in a small CPU mock test and the course runs. Train classification heads on cached full-view features from frozen backbones. Keep supervised local research, proxy probability calibration, and unlabeled competition inference as distinct run profiles.

**Tech stack** Python, PyTorch, torchvision, OpenCLIP, Pillow, NumPy, scikit-learn, PyYAML, and pytest. Pin compatible versions when scaffolding the project.

**Design sources** [Research intent](intents.md), [implementation conventions](CLAUDE.md), [pipeline diagram](architecture.html), and [course competition handout](../NNDL_Multi-label_Classification_Competition.pdf).

## Work order

| Order | Deliverable | Completion check |
| --- | --- | --- |
| 1–3 | Project setup, data reader, and split manifests | The course archive, labels, and split counts reconcile |
| 4–7 | Masks, features, classifiers, decisions, and metrics | Deterministic unit tests cover every classifier and decision path |
| 8–9 | CPU mock test and limited real-data smoke test | Shared runner completes both checks before the full grid |
| 10–11 | Subclass research and superclass rotations | Paired results and cohort counts support the planned comparisons |
| 12–13 | Competition calibration, full-view inference, and export | Two normalized vectors per test image and verified evaluator format for official export |
| 14 | Analysis and reproducibility package | Every report figure traces to saved outputs and a run manifest |

The commands below are planned entry points. Create and verify each one at the task that owns it. Tasks 1–12 use local data and can proceed while the live submission format is being confirmed. Task 13 separates local prediction generation from the official submission adapter.

## Constraints and defaults

- **Research cohorts.** A has a seen superclass and subclass, B has a seen superclass and held-out subclass, and C has a held-out superclass and its descendants. Seen and unseen status is relative to the run's training hierarchy.
- **Data roles.** Local research and permitted probability development use labeled course training images. The unlabeled course test set is reserved for final inference. Use `(source partition, filename)` as the stable image ID because filenames repeat across archives. Keep `description` as metadata.
- **Training.** Freeze both backbones in evaluation mode. Fit linear and hierarchical heads at 100% coverage only. Train one set of heads per training split and backbone, then reuse them across coverages, mask seeds, child scopes, and scores. CLIP zero-shot uses prompts for known subclasses.
- **Masking.** Resize RGB images to 224×224, apply a nested 14×14 patch mask, and normalize for the backbone. Use 25%, 50%, and 100% visibility. The first two have paired seeds. Full view is seed-independent.
- **Calibration.** Each hard gate uses the `ceil(0.95 × n)`-th smallest score on matched known validation. Equality passes. Competition probability calibration uses separate, out-of-fit proxy scores at full coverage. A branch or metric with no required support is unavailable.
- **Suggested run defaults.** Split seed `4776`, head seed `4777`, mask seeds `[11, 22, 33]`, and a fixed 50% gray fill shared by both backbones. Freeze these defaults and all split manifests before research runs. These values are implementation defaults for this plan.

## Task 1. Scaffold the project and pin run configuration

**Files** `pyproject.toml`, `configs/mock.yaml`, `configs/course.yaml`, `src/config.py`, `tests/test_config.py`. Record the resolved environment with the project's dependency lock or an equivalent reproducible version file.

- [x] Declare dependencies, the `src` package, and test configuration. Set up CPU execution for the mock and a configurable CPU, CUDA, or MPS device for pretrained inference.
- [x] Define config fields for data root, output root, device, checkpoints, prompt template, split and training seeds, ordered mask seeds, coverage, score, scope, and profile. Validate unknown profile names and unsupported coverage values at startup.
- [x] Use profiles `mock`, `research-child`, `research-parent`, `competition-dev`, and `competition`. Provide `RunConfig.write_resolved(run_dir)` for Task 8's runner to save the resolved config alongside every run output. Use `None` as the effective seed at 100% coverage.
- [x] Verify `python -m pytest tests/test_config.py -q` on CPU and log the resolved dependency versions.

Install the Python 3.12 environment with `uv sync --locked` and run the tests with `uv run --locked python -m pytest tests/test_config.py -q`. The resolved versions are recorded in `uv.lock`. Verification used CPython 3.12.10 on macOS arm64.

## Task 2. Implement and audit the course data reader

**Files** `src/data/course.py`, `tests/test_course_data.py`. **Produces** a course hierarchy and iterable image records keyed by source partition and filename.

- [ ] Read `train_data.csv`, `superclass_mapping.csv`, and `subclass_mapping.csv` with a CSV parser. Use `image`, `superclass_index`, and `subclass_index` for labeled records. Use the `(subclass_index, superclass_index)` pairs to derive the unique parent map and the mapping CSVs to recover names and official IDs.
- [ ] Use the released archive manifests as the image inventory. Load JPEG members under `train_images/` and `test_images/`. Support the corresponding extracted directories when their inventories match. Ignore archive metadata entries. Decode to RGB and verify each training record joins exactly once.
- [ ] Expose test records with absent targets. Keep label IDs 0–2 and 0–86 as the complete known training spaces. Reserve course IDs 3 and 87 for novel outputs. Remap noncontiguous IDs to dense model indices inside each run and retain the inverse maps.
- [ ] Test duplicate keys, ambiguous leaf-to-parent joins, repeated basenames in different source partitions, and withheld targets. Audit 6,288 labeled train images, 11,180 test JPEGs, 3 known parents, 87 known leaves, and 29 leaves per parent. Use the example prediction CSV only to identify its hard-label columns and audit its ID mismatch.
- [ ] Verify `python -m pytest tests/test_course_data.py -q`. Expose a read-only inventory check through `python -m src.run audit-data --config configs/course.yaml` once Task 8 adds the entry point.

## Task 3. Freeze local research and competition split manifests

**Files** `src/data/splits.py`, `configs/course.yaml`, `tests/test_splits.py`. **Produces** manifest records with image ID, role, original labels, cohort where applicable, known leaf and parent IDs, and a split identity hash.

- [ ] Within each original subclass, sort source training images by SHA-256 of `4776:course:train:<filename>`, breaking ties by filename. For a subclass with `n` images, set aside the first `floor(n/10)` as the known-validation pool and the next `floor(n/10)` as the labeled evaluation pool. Use the rest as the fitting pool. Fix membership before training.
- [ ] Sort each parent's subclass IDs by SHA-256 of `4776:<parent_id>:<subclass_id>`, breaking ties by numeric ID. Take successive disjoint pairs from that order for three subclass holdouts. For each split, use all images of held-out leaves as B. Use the three pools for fit, known validation, and A within retained leaves. All three superclasses remain known.

  | Subclass split | Bird held out | Dog held out | Reptile held out | Fit | Known val | A | B |
  | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
  | 0 | 75, 30 | 79, 9 | 50, 63 | 4,672 | 558 | 558 | 500 |
  | 1 | 14, 26 | 77, 49 | 34, 76 | 4,754 | 568 | 568 | 398 |
  | 2 | 16, 24 | 12, 7 | 3, 33 | 4,754 | 567 | 567 | 400 |

- [ ] Build three superclass rotations. Use every image of the held-out parent as C. Apply subclass split 0's leaf holdouts to the other two parents, giving local A and B negatives for parent AUROC. Keep held-out parents and leaves outside head fit, threshold validation, and prompts.

  | Held-out superclass | Fit | Known val | A | B | C |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Bird | 3,352 | 393 | 393 | 300 | 1,850 |
  | Dog | 3,058 | 372 | 372 | 402 | 2,084 |
  | Reptile | 2,934 | 351 | 351 | 298 | 2,354 |

- [ ] Build a separate competition fit manifest with all 87 known leaves. Combine the fitting and labeled evaluation pools for 5,682 head-fit images and reserve 606 known-validation images. Keep every official test image outside all labeled pools.
- [ ] Build separate proxy manifests from the full labeled training pool. Rotate the held-out parent ID `s` through 0–2. Hold out subclass split 1's leaves in each retained parent. Fit proxy heads only on the fitting pool for retained labels. Score the labeled evaluation pool at full view. Assign its zero-based row rank `j` within each subclass `c` to fold `(j + c) % 3`, so a proxy score image appears in only one proxy fold. Within each fold, classify scored rows as A, B, or C using its held-out classes. The `(A, B, C)` counts are `(131, 8, 67)`, `(125, 8, 67)`, and `(117, 9, 74)` for folds 0–2.
- [ ] Verify `python -m pytest tests/test_splits.py -q`. Check deterministic membership after input reordering, all counts above, disjoint image roles per run, nonempty known validation, no novel classes in fit or prompt lists, and two known parents per superclass rotation or proxy. Separate runs may use the same course examples in different roles. Keep fitted artifacts and manifests isolated by split.

## Task 4. Build nested masks, frozen backbones, and feature caching

**Files** `src/masking.py`, `src/backbones.py`, `src/features.py`, `tests/test_masking.py`, `tests/test_features.py`. **Consumes** course or mock image records. **Produces** keyed embeddings reused by all downstream runs.

- [ ] Resize deterministically to 224×224. Seed a local generator from a stable digest of the source image ID and mask seed. Take the first 49, 98, or 196 patch indices from one permutation. Fill the hidden patches before backbone-specific normalization. Test subset nesting, repeatable masks across row order and processes, identical masks for compared models, and full-view image identity across seeds.
- [ ] Wrap supervised torchvision ViT-B/16 with `IMAGENET1K_V1` and OpenCLIP ViT-B/16 with `pretrained="openai"`. Return supervised CLS embeddings and projected, L2-normalized CLIP embeddings. Freeze parameters and buffers, set evaluation mode, extract under inference mode, and materialize ordinary cached tensors for head training.
- [ ] Cache embeddings by dataset, exact split membership or manifest identity, backbone checkpoint, preprocessing, coverage, and effective mask seed. Include ordered image IDs with cached arrays. Cache known fit features only at full coverage, and cache full-view calibration and evaluation features once per partition, independent of mask seed.
- [ ] Verify `python -m pytest tests/test_masking.py tests/test_features.py -q` with a lightweight fixture. Check no gradient or buffer updates and no cache hits after an input-changing key changes. Exercise real checkpoints in Task 9.

## Task 5. Fit classifiers and expose consistent known-class distributions

**Files** `src/heads.py`, `tests/test_heads.py`. **Produces** parent probabilities `p_K(s|x)`, leaf probabilities `p_K(c|x)`, conditional leaf probabilities `p_K(c|s,x)`, and source logits for energy.

- [ ] Implement a flat linear leaf head and a hierarchical head with one parent softmax and one conditional softmax per known parent. Use leaf CE for flat training and superclass CE plus true-parent conditional subclass CE for hierarchical training. Optimize head weights only. As initial defaults use AdamW, learning rate `1e-3`, weight decay `1e-4`, batch size 256, and 20 epochs, with fixed order and initialization seeds. Use smaller limits in smoke runs.
- [ ] For CLIP zero-shot, use `a photo of a {label}` with the first displayed alias from the course subclass mapping. Encode only known subclasses for the active split. Use checkpoint-scaled cosine logits and reuse the text embeddings for that split.
- [ ] In flat and CLIP zero-shot, sum joint leaf probabilities to derive the superclass distribution. Compute within-parent probabilities with a restricted softmax on the source logits. For the hierarchy, multiply parent probabilities by conditional probabilities for the joint leaf distribution. Tie-break by numeric class ID.
- [ ] Verify `python -m pytest tests/test_heads.py -q`. Test loss gradients in the true child block, dense ID remapping, parameter updates restricted to heads, probability normalization, and a case where the highest single leaf belongs to a different parent than the top parent marginal.

## Task 6. Implement scores, thresholds, and parent-first decisions

**Files** `src/scores.py`, `src/calibrate.py`, `tests/test_scores.py`, `tests/test_thresholds.py`. **Produces** raw novelty scores per image, each fitted threshold, attained known-validation acceptance, and consistent hard predictions.

- [ ] Route using the highest known superclass probability `ŝ_K`. Compute parent MSP as `1 − max_s p_K(s|x)`. Compute child MSP from global leaf probabilities or within-parent conditional probabilities. For energy at temperature 1, use `−logsumexp` on the same prepared vector globally and after restricting to the selected parent. Prepare logits using the flat and hierarchical centering conventions in `CLAUDE.md`, with native scaled cosine logits for CLIP zero-shot.
- [ ] Compute the raw child score on every labeled A or B example before either gate. Reuse parent routing across child scores and scopes and independently calibrate each child score/scope. Use known validation scores at the matching configuration. Set `k = ceil(0.95 × n)` and accept `u ≤ τ`, including ties. Share parent thresholds across child scores and scopes for the same split, backbone, classifier, coverage, and effective mask seed.
- [ ] Decode parent rejection as `(U_S, U_C)`. Decode child rejection under an accepted parent as `(ŝ_K, U_C)`. Otherwise select the highest-probability child in `ŝ_K`. Record when a gate cannot be calibrated because known validation is unavailable.
- [ ] Implement the pure probability composition function in `src/calibrate.py` using the equations in `CLAUDE.md`. Accept already computed `q_S` and branchwise `q_C` so the mock can check the formulas before probability calibrator fitting is implemented.
- [ ] Verify `python -m pytest tests/test_scores.py tests/test_thresholds.py -q`. Include 95 of 100 distinct scores, ties, disjoint gate rejections, degenerate one-class MSP, matched scope routing, logit offset invariance, all three output cases, and normalized probability composition. Confirm that global scoring can differ from the routed hard prediction.

## Task 7. Implement metric and result contracts

**Files** `src/metrics.py`, `tests/test_metrics.py`. **Produces** labeled research metrics and testable competition metric calculations when targets are available.

- [ ] Compute child SFR as B's acceptance under the child threshold before parent rejection. Compute child AUROC with B positives and A negatives using raw scores. Compute superclass SFR as C's acceptance under the parent threshold and superclass AUROC with C positives and pooled A+B negatives.
- [ ] Report cohort counts. For closed-set diagnostics, report parent accuracy separately on A and B and routed child accuracy on A before rejection. Log attained known-validation acceptance per gate and joint known acceptance when comparing hard decisions. Emit an unavailable value for a metric whose required labels, thresholds, or cohorts are absent.
- [ ] Test the course metric semantics with labeled fixtures. Superclass seen is A+B and unseen is C. Subclass seen is A and unseen is B+C. Compute overall, seen, and unseen accuracy per level, plus overall categorical cross-entropy from the true-label probabilities. Carry the decoder identity with accuracy. Keep exact evaluator reduction and numerical conventions in the submission adapter once confirmed.
- [ ] Verify `python -m pytest tests/test_metrics.py -q`. Test AUROC ties, zero-support groups, and a B example rejected by the parent whose child score still counts for child SFR.

## Task 8. Connect the runner and pass the small mock test

**Files** `src/run.py`, `configs/mock.yaml`, `tests/test_mock_pipeline.py`, and `tests/fixtures/mock_course.py`. **Produces** the first end-to-end run on CPU.

- [ ] Build a deterministic in-memory RGB fixture with two known parents, two known subclasses per known parent, one unseen child label under a known parent, and one unseen parent with its own child. Supply 8 fit, 20 known-validation, and 4 A, 2 B, and 2 C evaluation images. Use a lightweight deterministic feature function and tiny learned heads. Provide crafted score and probability cases to verify each route independently of classification quality.
- [ ] Connect data, masks, cached features, heads, threshold calibration, hard decisions, and metrics through the same functions the course profiles will use. Run the mock through global and within-parent scoring at 25%, 50%, and 100% coverage. Include a full-view probability bookkeeping fixture with normalized vectors and both routes into the novel subclass bucket.
- [ ] Add `python -m src.run audit-data --config configs/course.yaml` and `python -m src.run mock --config configs/mock.yaml`. Write run metadata and one result record per configuration to a configurable output directory. Include split, model, score, scope, coverage, effective seed, thresholds, acceptance, support, and metric values where applicable.
- [ ] Verify the two commands and `python -m pytest -q`. For the mock, assert one full-view result per model/score/scope, deterministic repeat runs, and completion without checkpoint downloads or reads from the course release.

## Task 9. Run a small real course-data smoke test

**Files** `src/run.py`, `configs/course.yaml`. **Depends on** Task 8 passing.

- [ ] Expose `python -m src.run research-child --config configs/course.yaml --split 0 --smoke`. Select at most two images per subclass per role after assigning roles. Include all three known parents and keep a nonempty known validation set. Use short head training and one mask seed. Store smoke outputs apart from research results.
- [ ] Exercise both pretrained wrappers, four trained-head setups and CLIP zero-shot. Run one matched full-view and one masked condition through feature extraction and scoring. Confirm cache reuse, stable IDs, finite embeddings/metrics, and reloadable checkpoints and predictions.
- [ ] Verify the smoke command with approved checkpoint access and available hardware. Record the device, resolved weight versions, batch sizes, and runtime. Use this run to verify real integration and size the full grid.

## Task 10. Run the primary course subclass experiments

**Command** `python -m src.run research-child --config configs/course.yaml --all-splits`.

- [ ] Run the full paired grid on the three subclass holdouts. Use both trained heads on both backbones and CLIP zero-shot. For each setup evaluate MSP and energy across global and within-parent scopes. Evaluate both masked coverages at all three fixed seeds, and full view once.
- [ ] Save 140 result rows per split, totaling 420 rows with the proposed defaults. Reconcile five setups × four score/scope pairs × `(2 × 3 + 1)` coverage/seed conditions. Confirm identical A/B membership and paired masks across comparisons and no score re-fit on A/B.
- [ ] Save per-image raw scores, `ŝ_K`, truth cohort, and row IDs sufficient to recompute aggregate results. Compare RQ1 by coverage with full view as the common reference. Compare RQ2 within each matched split, model, score, coverage, and seed. Record attained known-validation rates and qualify SFR comparisons when rates differ. Report AUROC as complementary ranking evidence.

## Task 11. Run the course superclass rotations

**Command** `python -m src.run research-parent --config configs/course.yaml --all-splits`.

- [ ] Run the five classifier setups at full view for each of the three whole-parent holdouts. Fit the parent MSP threshold on that rotation's known validation. Score C versus A+B and report C SFR, AUROC, A/B closed-set routing accuracy, and support. Reconcile 15 parent-only result rows.
- [ ] Verify that only the two retained parents participate in each classifier and that no descendant of the held-out parent appears in training or prompts. Keep this result table separate from the subclass grid. Use the full-pool folds in Task 12 for competition probabilities. An extra whole-parent holdout inside this rotation would leave one known parent and constant MSP.

## Task 12. Fit and validate competition probability calibration

**Files** `src/calibrate.py`, `tests/test_probabilities.py`. **Command** `python -m src.run competition-dev --config configs/course.yaml`. This lane assumes the course allows proxy folds on its labeled training data.

- [ ] Score the three full-pool proxy folds from Task 3 using fold-specific heads and prompt lists. Use `C` as positive for parent calibration and `A+B` as negative. Use `B` as positive for child calibration and `A` as negative. Within-parent child scoring uses the true retained parent for development rows and each candidate parent for inference. Global child scoring can reuse the same raw score across candidate branches.
- [ ] Fit a regularized logistic calibrator per classifier setup for the parent score and per setup, score, and scope for child novelty. Fit child calibrators by candidate parent when supported. Pool out-of-fit child data across retained parents at the same setup, score, and scope when a branch lacks either target outcome. Mark dependent outputs as unavailable if required proxy data lack support after pooling.
- [ ] Evaluate proxy reliability using held-out proxy folds and disjoint score-image IDs, then refit calibrators on all permitted proxy scores. Save fold membership, class counts, score ranges, calibrator settings, estimated probabilities, and reliability results. Record that the proxy models route among two parents and the final model routes among three, which can shift score distributions.
- [ ] Pass fitted probabilities into the composition function from Task 6. Preserve an internal numeric class order with novel IDs 3 and 87. Check finite, nonnegative, normalized probabilities, with the novel subclass probability at least as large as the novel superclass probability. Handle independent marginal argmax and the parent-first hard decoder according to their own definitions.
- [ ] Verify `python -m pytest tests/test_probabilities.py -q`. Include the all-known and all-novel boundaries, per-parent child calibration, pooled fallback, missing outcome, and a case where the two decoding methods disagree.

## Task 13. Run full-view competition inference and verify export

**Files** `src/competition.py`, `tests/test_competition.py`. **Command** `python -m src.run competition --config configs/course.yaml`.

- [ ] Fit the selected final model and decision thresholds at full view on the complete known hierarchy with its reserved validation. Select the model and score configuration using labeled research and permitted proxy evidence before official test inference. Apply Task 12's probability calibrators and the parent-first hard decoder to every image in the test archive.
- [ ] Write internal per-image predictions and, where supported, numeric-order 4-entry and 88-entry probability vectors. Validate exactly 11,180 unique archive IDs, no extras or omissions, legal labels, consistent hard predictions, and normalized probability vectors. Use `image,superclass_index,subclass_index` as the observed hard-label schema. The example CSV's 1,197 extra IDs are outside the local archive inference inventory.
- [ ] Verify the live evaluator's expected image IDs and order, probability file format and class order, label derivation, and metric conventions. Check exact key alignment before export. Generate the official submission only once the current contract is confirmed. Keep local predictions distinct from official results. Use scorer output for official accuracy and cross-entropy because the test archive has no local targets.
- [ ] Verify `python -m pytest tests/test_competition.py -q`. Test ID mismatch, missing probability support, class ordering, numerical validation, and the final scorer format using an authoritative template when available.

## Task 14. Analyze results and package reproducibility

**Files** `notebooks/` or a small analysis script, `results/`, and the final report source and PDF.

- [ ] Plot SFR versus coverage and paired global/within-parent SFR differences across splits and mask seeds. Show AUROC and attained known validation acceptance. Keep the one full-view result per condition when summarizing across seeds. Show superclass rotation results and official full-view metrics separately.
- [ ] Retain experiment configs, dependency versions, seeds, manifest hashes, threshold and calibrator outputs, and run commands. Explain the course-only design with a mock verification step, the limitations of occlusion and proxy-to-final calibration, and any known overlap between held-out labels and pretraining.
- [ ] Write the NeurIPS-format final report with methods, equations or an algorithm box, experiments, limitations, and individual team contributions. Include the code needed to reproduce tables and figures. Verify that each reported number traces to its source run record and that the new environment can reproduce the mock and a selected labeled result.
