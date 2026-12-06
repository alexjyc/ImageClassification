# CLAUDE.md

Columbia NNDL final project: **"More Evidence, More Confidently Wrong? Silent Failures on Unseen Subclasses"** (Sally Go, Yechan Jeon).

- Historical proposal: `NNDL Project Proposal.pdf`
- Goals, RQs, commitments: `intents.md`. Read it before changing anything about the experimental protocol.
- Pipeline diagram: `architecture.html`
- Ordered implementation checklist: `tasks.md`
- Report figures, tables and captions from saved results: [README.md § Analysis](README.md#analysis)

Tasks 1–13 are implemented and verified. The general Project Handout governs grading and submission. This project uses the released image data for its own research questions, with project metrics on labeled splits and two local archive CSVs. [Project Handout](<../Project Handout.pdf>) · [Evaluation criteria](intents.md)

Run `python -m src.run mock --config configs/mock.yaml` for the CPU check, `python -m src.run audit-data --config configs/course.yaml` for the inventory, or `python -m src.run research-child --config configs/course.yaml --split 0 --smoke` for the T4 smoke run. The subclass grid and superclass rotations use `research-child --all-splits` and `research-parent --all-splits`. `python -m src.subclass_report results/course/research-child` verifies and summarizes the subclass results. The retained commands `competition-dev` and `competition` run proxy calibration and local archive inference with the same course preset.

## What we are testing

- Predict a superclass and subclass per image. The test set can contain three cases with respect to the training hierarchy.

| Cohort | True case | Target superclass | Target subclass |
|---|---|---|---|
| A | Seen superclass, seen subclass | Known superclass ID | Known subclass ID |
| B | Seen superclass, unseen subclass | Known superclass ID | Unknown subclass `U_C` |
| C | Unseen superclass | Unknown superclass `U_S` | Unknown subclass `U_C` |

All descendants of an unseen superclass are unseen in the training hierarchy. The course mappings assign `U_S` and `U_C` IDs 3 and 87. Write the local probability vectors in numeric class order.

- **Silent failure** means accepting the subclass of an image whose true superclass is seen and whose true subclass is unseen.
- **RQ1** asks whether increasing visible image coverage ρ increases silent failures.
- **RQ2** asks whether scoring subclass novelty within the predicted known superclass reduces silent failures compared with global scoring.

## Known-class distributions and novelty scores

Use `S_known` for training superclasses, `C_known` for training subclasses, and `C_s` for the known subclasses of superclass s. Each known subclass belongs to one known superclass. Let `p_K` denote probabilities over the known classes.

- **Flat head and CLIP zero-shot** use softmax over known subclass logits. Sum the probabilities in `C_s` to obtain `p_K(s|x)`. Obtain `p_K(c|s,x)` by renormalizing within `C_s`, using softmax of the restricted logits for numerical stability.
- **Hierarchical head** learns `p_K(s|x)` and `p_K(c|s,x)` separately. Its known subclass distribution is `p_K(c|x) = p_K(s(c)|x) · p_K(c|s(c),x)`.
- **Parent routing** selects `ŝ_K = argmax_s p_K(s|x)` with fixed class ordering for ties. The parent novelty baseline is `u_S(x) = 1 − max_s p_K(s|x)`.
- **MSP score**: global subclass novelty is `1 − max_c p_K(c|x)`. Within superclass s, it is `1 − max_{c∈C_s} p_K(c|s,x)`.
- **Energy score**: `u_E(x) = −log Σ_c exp(g_c(x))`, where `g_c` = unnormalized subclass logits.
  Global energy uses `C_known`. Within-superclass energy restricts the same logit vector to `C_s`. Compute logsumexp stably and use the logit conventions below.

## Hard decisions and research metrics

Calibrate parent and child thresholds on the same known validation split at the matching coverage and mask seed. For each gate, use the score at index `ceil(0.95 · n) − 1` in ascending order, where n is the number of known validation scores. Accept scores at or below the threshold, including ties, so each gate accepts 95% when feasible and at least 95% with rounding or ties. The fraction accepted by both gates can be lower than 95%. Compute the child threshold for each score and scope with the routed `ŝ_K` and all known validation examples before parent rejection. The parent threshold can be reused across child scores and scopes for an otherwise identical configuration.

Both thresholds require a nonempty known validation split. If the course provides no known validation images, draw them from permitted seen training data before fitting heads. If the protocol leaves no eligible validation images, mark threshold-dependent outputs and metrics as unavailable.

1. Route to `ŝ_K`. If `u_S(x) > τ_S`, output `(U_S, U_C)`.
2. Otherwise, if the child score `u_C(x; ŝ_K) > τ_C`, output `(ŝ_K, U_C)`.
3. Otherwise, output `(ŝ_K, argmax_{c∈C_ŝ_K} p_K(c|ŝ_K,x))`, with fixed class ordering for ties.

For RQ1 and RQ2, evaluate the child score with the same `ŝ_K` for both scopes before parent rejection. Use all cohort B test images as positives, including images whose true parent differs from `ŝ_K`. SFR is the fraction of positives with `u_C ≤ τ_C`. Child AUROC uses B as positives and A as negatives. Lower within-parent SFR at matched calibration supports RQ2. AUROC provides a complementary measure of ranking. Report attained known-validation acceptance for both gates and qualify SFR comparisons when attained acceptance differs across scopes or coverages.

Report parent SFR as the fraction of C accepted by the parent gate, and parent AUROC with C as positives and A and B as negatives. As closed-set diagnostics before either rejection gate, report parent routing accuracy separately on A and B, and routed known-subclass accuracy on A. Report the fraction of A accepted by both gates separately if comparing joint hard decisions. Include counts for A, B, and C in each reported test split.

## Labeled proxy evaluation and archive predictions

Use unmasked 100% coverage for labeled proxy accuracy and categorical cross-entropy. Report overall, seen, and unseen accuracy at both levels and mean categorical cross-entropy from true-label probabilities. Superclass seen and unseen use A+B and C. Subclass seen and unseen use A and B+C. Report the research coverage experiments separately. The full-hierarchy archive CSVs contain parent-first labels and numeric-order 4-entry superclass and 88-entry subclass probability vectors. Accuracy and cross-entropy require labeled targets.

### Probabilities for cross-entropy

Fit probability calibrators separately from the decision thresholds. Build full-view proxy development folds from the three-superclass labeled course training pool. In fold i, hold out superclass i and the leaves from subclass split i under each retained superclass. The folds have disjoint score images and disjoint novel-child positive identities. Score proxy examples with fold-specific heads trained on retained labels and distinct fit examples. Exclude the proxy unseen labels from CLIP zero-shot prompts in each fold. Fit the parent calibrator per backbone/classifier setup and the pooled child calibrator per setup, score, and scope on those out-of-fit scores. Record fold assignments and compare proxy reliability by holding out one fold at a time. The full-hierarchy model routes among three parents, while the proxy models route among two. Record this transfer limitation, including the different score ranges. A nested whole-superclass holdout inside a two-parent research rotation would produce constant superclass MSP. Reserve the unlabeled archive for inference. If the proxy data cannot support calibration, mark the affected probability outputs as unavailable.

- `q_S(x) = P(true superclass is unseen | x)` uses the parent novelty score, with held-out whole superclasses as proxy positives and retained superclasses as proxy negatives.
- `q_C(s,x) = P(true subclass is unseen | x, true superclass = s)` applies to each candidate known superclass s. Use held-out subclasses under retained superclasses as positives and retained subclasses as negatives. For within-superclass scope, score each proxy example against its true retained superclass and each inference image against the candidate s for that branch. The global score is shared across branches.

With 27 novel-child positives, use a shared child calibrator as the primary estimate for both scopes, pooling out-of-fit examples across true retained superclasses within each setup, score, and scope. Report seen-child and novel-child support by true superclass for each held-out fold and for the pooled fit. If the pooled child fit or the parent fit lacks either outcome, mark the affected probability metrics as unavailable pending a permitted calibration method.

For the internal encoding with one unknown bucket at each level, construct these probabilities for each example.

```text
P(U_S | x) = q_S(x)
P(s | x) = (1 − q_S(x)) p_K(s | x)
P(c | x) = P(s(c) | x) (1 − q_C(s(c), x)) p_K(c | s(c), x)
P(U_C | x) = q_S(x) + Σ_s P(s | x) q_C(s, x)
```

The superclass and subclass vectors each sum to one. The collapsed unknown child bucket `U_C` includes all probability mass for an unknown parent and the novelty mass from each known branch. Separate argmax over the two vectors can produce a different result from the joint hard decoder, including a child outside the highest-probability parent. Report the decoder with each labeled accuracy result. Use the parent-first decoder for local archive hard labels.

## Experimental factors

| Factor | Levels |
|---|---|
| Backbone (frozen) | supervised ImageNet ViT-B/16, CLIP ViT-B/16 |
| Classifier | flat linear head, hierarchical head (both backbones); CLIP zero-shot (no head) |
| Score | MSP, energy |
| Scope | global, within-`ŝ_K` |
| Coverage ρ | 0.25, 0.5, 1.0 (test-time only) |
| Mask seeds | 11, 22, 33 at partial coverage; one seed-independent full view |

A *configuration* = (dataset split, backbone, classifier, score, scope, ρ, mask seed). Calibrate `τ_C` per configuration and `τ_S` per (dataset split, backbone, classifier, ρ, mask seed). Use the frozen split identity in both keys. At ρ=1.0, omit the seed from both keys.

## Invariants: do not break these

1. **Backbones are frozen.** Keep them in evaluation mode and use inference mode for feature extraction so cached embeddings and backbone buffers stay stable. Materialize ordinary cached feature tensors for training the heads. Optimize only head parameters.
2. **Final heads are trained once on full (ρ=1.0) known training images.** Proxy folds have their own full-image fit. All heads stay fixed across coverage levels and mask seeds.
3. **Masking is inference-time only**, and is applied identically to known val, known test, and novel test.
4. **Nested masks** pair the visible patches at ρ=0.25 ⊂ ρ=0.5 ⊂ ρ=1.0 for a given image and seed. Seed one patch permutation from the mask seed and stable image ID, then reveal the first `ceil(ρ·N)` patches. Use `(source partition, filename)` for course image IDs because filenames repeat across the train and test archives.
5. **Recalibrate both thresholds at every ρ and seed** using known validation images masked the same way. Compute both once at ρ=1.0.
6. **Evaluation stays outside fitting.** Each labeled split excludes its scored images and held-out classes from head fitting and known-validation threshold calibration. Proxy probability calibration uses only labeled out-of-fit scores, and reliability uses held-out folds. The unlabeled archive stays outside all model fitting and selection.
7. **Seeds are explicit and logged** for the class hold-out split, head training, and masks.
8. **No code or data from the CS 4995 project [8].** Only the idea is reused.

## Experiment order

1. **Small mock test.** Run the shared pipeline on a deterministic in-memory fixture with cohorts A, B, and C, two known superclasses with at least two known subclasses each, and a lightweight CPU feature extractor. Check nested masks, thresholds, routing, metrics, and probability bookkeeping. Use a small real course-data smoke test to check the pretrained wrappers before full runs. Only real course runs contribute research results.
2. **Course subclass research.** Retain bird, dog, and reptile in every split. Hold out selected subclasses within each superclass. Partition images of retained subclasses into head fit, known validation, and labeled A evaluation. Use the held-out subclasses for B evaluation. Run the paired coverage and scoring-scope grid here for RQ1 and RQ2.
3. **Course superclass research.** Rotate the held-out superclass across bird, dog, and reptile. Its entire branch supplies C. Keep A and B in the two retained superclasses for parent novelty evaluation. Run the five classifier setups at 100% coverage with the parent MSP gate. Report parent SFR on C and parent AUROC for C versus A+B. Fit probability calibrators on the separate proxy folds.
4. **Proxy evaluation and archive inference.** Evaluate the calibrated probabilities on held-out labeled proxy folds and select the final setup from labeled results. Train with all three seen superclasses and all 87 seen subclasses with known validation reserved. Score the unlabeled test archive at full coverage and use its 11,180 image IDs for both local CSVs. The archive supplies predictions without measured accuracy or cross-entropy.

## Course data format

- `data/train_data.csv` gives 6,288 image IDs and their superclass and subclass indices. Derive the unique subclass-to-superclass map from those pairs. Use the two mapping CSVs for display names and official IDs. Use `description` as metadata only.
- The train and test archives contain 6,288 and 11,180 RGB JPEGs at 64×64. Read only the image members under `train_images/` or `test_images/`. Join training labels by filename within the source partition. Keep the unlabeled test archive outside fitting, threshold calibration, and research evaluation.

## Configuration and implementation defaults

The course preset defines the checkpoints, prompt, and seeds. Tasks 4–6 implement shared preprocessing, frozen feature extraction, classification, and novelty scoring.

Run course inference on a Compute Engine T4 with `device: cuda` and `feature_batch_size: 16`, verified by the real-image smoke run. [Compute Engine setup and verification](docs/gcloud-t4.md)

- **Checkpoints**: supervised ViT-B/16 = `torchvision` `ViT_B_16_Weights.IMAGENET1K_V1` (ImageNet-1k only). Do **not** swap in timm's default `vit_base_patch16_224`: it is IN-21k pretrained, which changes the pretraining comparison. CLIP ViT-B/16 = `open_clip` (`ViT-B-16`, `pretrained="openai"`). Both identifiers are pinned in `configs/course.yaml`.
- **Features**: ViT = CLS embedding. CLIP = projected, L2-normalized image embedding (zero-shot needs it). The OpenAI checkpoint uses QuickGELU as specified by its pretrained tag, and the feature cache identifies that activation. Use the same embedding for the CLIP heads.
- **Patch grid** uses 16×16-pixel ViT patches. A 224×224 image has a 14×14 grid of 196 patches. The three coverage levels reveal 49, 98, and 196 patches, respectively.
- **Occlusion order and fill** use a shared bicubic resize to 224×224, fill hidden patches with 50% gray, then apply backbone-specific normalization. Both backbones receive the same masked RGB image.
- **Hierarchical training** uses CE on s plus CE on c within the true s, equivalent to joint negative log-likelihood. The routed subclass can differ from the maximum of the global joint distribution used by MSP.
- **Energy logits** use temperature 1 by default. For a flat head, center the learned logits over `C_known` per image to fix the common offset that softmax CE leaves unidentified. For CLIP zero-shot, use the scaled cosine similarities with their native origin. For a hierarchical head, let a and b be the parent and child logits. Center a across known parents and center b separately within each parent. Use `g_c = (a_{s(c)} − mean(a)) + (b_c − mean(b_{C_s(c)}))`. This fixes input-dependent shifts that leave the hierarchical training loss unchanged. Both energy scopes use the same vector. Restriction retains the candidate parent's logit term for the hierarchical head and the logsumexp can depend on the number of known children in that branch. The hierarchical probabilities come from the separate parent and conditional softmaxes. Joint log-probabilities would give constant global energy. Record these conventions because they determine the energy values.
- **CLIP zero-shot logits**: `model.logit_scale.exp()` (≈100) · cos(image_emb, text_emb) over known subclass prompts. The configured template is `a photo of a {label}`. Task 5 uses the first displayed alias for each retained subclass.
- **Caching** keys include the dataset revision, manifest identity, partition role, ordered image IDs, backbone checkpoint, device, preprocessing settings, coverage, and effective mask seed. Cache ρ=1.0 once per partition and preprocessing setup, independent of mask seed. Head training features are cached at ρ=1.0 only.
- **No train-time augmentation** by default, because features are cached.

## Reproducibility and external dependencies

- The course preset uses split seed `4776`, head seed `4777`, and ordered mask seeds `[11, 22, 33]`. Task 3 generated ten JSON manifests in `results/course/manifests/`. Record the manifest identity and resolved config with each future run.
- Record the grading and submission criteria from the general Project Handout and the labeled metrics from the project plan and TA feedback. [Project Handout](<../Project Handout.pdf>) · [Evaluation criteria](intents.md)

## Repository layout

The runner supports the mock, data audit, capped subclass smoke test, full subclass research grid, superclass rotations, training-only probability calibration, and local archive inference.

```
configs/            # mock and course presets, checkpoint IDs, and seeds
src/
  config.py         # validated mock and course run configuration
  data/course.py    # course reader, hierarchy, and inventory audit
  data/mock.py      # deterministic in-memory mock images and manifest
  data/splits.py    # split rules, membership, and manifest identities
  masking.py        # nested patch masks (permutation per image×seed)
  backbones.py      # frozen ViT / CLIP wrappers → features
  features.py       # feature extraction + cache
  heads.py          # flat, hierarchical, CLIP zero-shot
  scores.py         # MSP / energy × global / within-ŝ_K for routed scores
  calibrate.py      # known-val thresholds, hard decisions, and probability composition
  metrics.py        # SFR, AUROC, accuracy, cross-entropy
  competition.py    # local archive alignment, output validation, and CSV writing
  competition_selection.py # rank setups using labeled research and proxy results
  run.py            # mock, course audit, smoke test, and research holdout CLI
  subclass_report.py # reconstruct subclass metrics and write the paired comparisons
  competition_dev.py # score proxy examples and compose held-out probabilities
  proxy_calibration.py # fit held-out and pooled calibrators and write reliability reports
results/course/manifests/  # generated JSON, one file per split
results/course/smoke/      # real-image smoke artifacts and telemetry by split
results/course/research-child/ # full subclass results, scores, and paired analysis
results/course/research-parent/ # full-view superclass results, scores, and checkpoints
results/course/competition-dev/ # proxy manifests, scores, probabilities, and calibrators
results/course/competition/ # local archive predictions and probability CSVs
results/mock/       # generated config, manifest, cached features, and mock results
notebooks/          # analysis + figures only, no core logic
tests/
```

## Conventions

- Python + PyTorch. AUROC via `sklearn.metrics.roc_auc_score`.
- All randomness flows from config seeds. Never call an unseeded RNG.
- Results rows carry every factor column (backbone, head, score, scope, ρ, seed, split), both thresholds, attained validation acceptance for each gate, and the applicable metrics. Aggregate across seeds in analysis.
- Keep score functions pure with inputs for logits or probabilities, the candidate parent when needed, and the hierarchy mapping.

## Tests that must exist before trusting results

- Nesting: visible(0.25) ⊂ visible(0.5) ⊂ visible(1.0) for random images and seeds. Patch counts are 49/98/196.
- Determinism: same (image, seed) → same mask.
- Thresholds: each gate accepts exactly 95 of 100 distinct known validation scores. Include ties and rounding cases, disjoint gate rejections, separate split identities, and the seed-independent full-coverage case.
- Probabilities: flat and CLIP parent marginals sum known leaves correctly. Flat within-parent MSP equals MSP of `softmax(logits[C_s])`. Hierarchical joint probabilities sum to one.
- Routing: exercise parent rejection, child rejection, and full acceptance for every classifier type. Use an example whose global top subclass falls outside the selected parent's branch. Confirm that RQ scoring still includes child scores from parent-rejected examples and uses the same route for both scopes.
- Energy: the proposed centered scores are invariant to a shared input-dependent offset across trained flat logits or hierarchical parent logits and to independent offsets in hierarchical child blocks. Check that both scopes use the same prepared logit vector.
- Splits: each unseen superclass has zero descendants in head training, known val, and known prompts. Unseen child classes stay out of those same inputs. Proxy score images and novel-child positive identities are disjoint across folds, and the unlabeled archive stays outside fitting.
- Probability calibrators: exercise the pooled child fit in both scopes, verify support counts by true retained superclass, and check for unavailable metrics when a required fit lacks either outcome.
- Open-set probabilities: both vectors are nonnegative and normalize on every example. At `q_S=1`, all mass goes to `U_S` and `U_C`. At `q_S=0` and all `q_C=0`, recover the known-only distributions. Test branch-specific novelty, a case where independent argmax labels differ from joint decoding, and the numeric column order of the local CSV vectors.
- Backbones run in evaluation mode with `requires_grad=False` on their parameters. Parameters and buffers are unchanged after feature extraction and head training. Cache keys differ when the dataset, partition membership, or preprocessing changes.

## Interpretation guardrails

- Occlusion is itself a distribution shift. Describe a coverage effect as "under patch occlusion", not as "more evidence" in general.
- Compare scopes (RQ2) within the same backbone, head, score, coverage, seed, and split with matching parent routing.
- Report variability across mask seeds (ρ < 1.0 only) and hold-out splits. Do not report single-seed numbers as findings.
- The backbones differ in pretraining objective and data. Interpret their performance difference as a comparison of the pretrained backbones.
- Check whether held-out subclasses overlap the backbone's pretraining labels (ImageNet-1k for the supervised ViT), and report the overlap.
- Per subclass research holdout split, run 40 masked cells per seed (5 classifier setups × 4 score/scope pairs × 2 masked coverage levels) and 20 full-view cells once. Per superclass rotation, run five full-view parent-only evaluations.
