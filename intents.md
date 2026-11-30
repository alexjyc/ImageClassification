# Intents — More Evidence, More Confidently Wrong?

The original proposal (`NNDL Project Proposal.pdf`, Sally Go and Yechan Jeon, Columbia NNDL) records the initial research design. This file records the revised intent, including novelty at both label levels and a course-only experiment plan. Verification covers the CPU mock, real-image T4 smoke test, full subclass grid, whole-superclass rotations, training-only proxy calibration, and full-view T4 inference. See [the implementation guide](CLAUDE.md) for design details and [the task checklist](tasks.md) for progress.

## 1. Task

For each image, predict a **superclass** (e.g. bird) and a **subclass** (e.g. hawk). The full task covers three cases.

- **A.** Seen superclass and seen subclass.
- **B.** Seen superclass and unseen subclass.
- **C.** Unseen superclass, whose descendants are also unseen.

The course mappings assign novel superclass ID 3 and novel subclass ID 87.

## 2. The problem we care about

A closed-set classifier must map an image of an unseen subclass to some known subclass, sometimes with high confidence.

| Term | Meaning |
|---|---|
| **Silent failure** | An unseen-subclass image whose true superclass was seen passes the child novelty gate (`u(x) ≤ τ`). |
| **Visible failure** | The child novelty score flags the image (`u(x) > τ`), making the error easier to catch. |

## 3. Research questions

- **RQ1. Coverage.** For unseen subclasses of seen superclasses, does seeing *more* of the image make silent failures *more* likely?
  - Motivation: in S. Go's prior CS 4995 course project with P. Raghunath and J. Kim [8], agents received 0, 1, or 2 supporting paragraphs. Higher coverage sometimes increased silent failures, turning abstentions into confident wrong answers. S. Go designed that project's coverage logic. We test whether the same reversal shows up in vision.
  - Lever: inference-time image coverage ρ ∈ {0.25, 0.5, 1.0} via nested patch occlusion.
- **RQ2. Scoring scope.** For the same novelty setting, does scoring within the best known superclass `ŝ_K` reduce silent failures compared with scoring globally over all known subclasses?
  - Motivation: fine-grained semantic shift, where new classes resemble known ones, is particularly challenging (Vaze et al. [4]). An unseen bird is still a bird. (Our rationale: the informative comparison is against the other known birds.)
  - Both scopes use the same `ŝ_K`, computed before superclass rejection. Calibrate each scope separately to the same known-validation acceptance target.

## 4. Factors we vary (and why)

| Factor | Levels | Question it isolates |
|---|---|---|
| Backbone (frozen) | supervised ImageNet ViT-B/16 or CLIP ViT-B/16 | How does confidence on unseen subclasses differ between checkpoints? |
| Classifier | flat linear head, hierarchical head `p(c\|x) = p(s\|x)p(c\|s,x)`, or CLIP zero-shot (prompts over known subclass names) | Does classification structure matter? |
| Child novelty score | MSP `1 − max_c p(c\|x)` or energy `−log Σ_c exp g_c(x)` | Probability-based vs. full-logit score |
| Child score scope | global (all known subclasses) or within the best known superclass `ŝ_K` | RQ2 |
| Coverage ρ | 0.25, 0.5, 1.0 (inference only) | RQ1 |
| Mask seed | 11, 22, and 33 paired at partial coverage, with a single full-view result | Robustness to which patches are shown |

Flat and CLIP zero-shot models sum known subclass probabilities to obtain known superclass probabilities. The hierarchical head learns superclass probabilities directly. All three use the same top-down decoding rule. Select `ŝ_K` from the known superclass probabilities and apply the global superclass novelty gate (baseline superclass MSP). If the superclass is rejected, both levels return novelty. If it is accepted, apply the child novelty gate. An accepted child prediction is chosen within `ŝ_K`.

## 5. What we measure

**Research.** The main subclass runs retain all three superclasses. The primary metric is child SFR, the fraction of B that passes the child novelty threshold. Child AUROC uses B as positives and A as negatives. Both metrics use child scores before superclass rejection. Compare configurations per coverage and summarize variability over paired mask seeds and subclass holdouts. Report superclass novelty separately in the full-view whole-superclass rotations. Superclass SFR is the fraction of C that passes the superclass novelty threshold. Superclass AUROC uses C as positives and A and B as negatives.

Report A, B, and C counts on labeled evaluation splits. Record zero for a verified empty cohort and leave its metrics undefined. For the closed-set accuracy diagnostics, use the top-down superclass and subclass predictions before either novelty gate. Report superclass accuracy separately on A and B, and known-subclass accuracy on A.

**Labeled proxy evaluation.** Following TA feedback, use the full-view proxy folds to report mean categorical cross-entropy and overall, seen, and unseen accuracy at both levels. At the superclass level, A and B are seen and C is unseen. At the subclass level, A is seen and B and C are unseen. Report accuracy separately for parent-first thresholded decisions and independent marginal argmax at each level.

Cross-entropy uses normalized probabilities calibrated separately from the hard-decision thresholds. In proxy fold i, hold out superclass i and the subclass pair from research split i under each retained superclass. This gives disjoint scored images and novel-child positive subclass identities across folds. Exclude proxy holdouts from the fold's head training and zero-shot prompts, and evaluate calibrators on held-out folds. Estimate `q_S` for unseen superclass and `q_C(s)` for unseen subclass conditional on true seen superclass `s`. Evaluate within-superclass scores for each candidate known branch when forming the vectors.

With 27 novel-child positives, pool out-of-fold child scores across retained superclasses within each classifier setup, score, and scope for the primary child calibrator. Report seen-child and novel-child support by true superclass. Mark probability metrics as unavailable if the proxy data lack seen or unseen examples at a required level.

Internally, `P(s) = (1 − q_S) p_K(s)` for known superclass `s`, and `P(U_S) = q_S` for superclass novelty. A known subclass `c` with parent `s` receives `P(c) = P(s)(1 − q_C(s)) p_K(c | s)`. The novel subclass bucket receives `P(U_C) = q_S + Σ_s P(s) q_C(s)`. Here `p_K` denotes normalized probabilities over known labels in the relevant scope.

**Unlabeled archive inference.** Use the selected full-view model with all three known superclasses and 87 known subclasses. The T4 run produced local CSV outputs for all 11,180 archive images, with parent-first hard labels and numeric-order 4-entry and 88-entry probability vectors. The archive has no targets, so its cohort counts, accuracy, and cross-entropy are unavailable.

## 6. Commitments (non-negotiable for validity)

1. **Backbones stay frozen.** Head training uses frozen features.
2. **Experimental heads train once on full images from the known training split** and stay fixed across coverage levels. Only the visual evidence at inference time changes with ρ.
3. **Hard thresholds use known validation images only.** For each gate and applicable configuration, set the threshold to the `k`th-smallest score among `n` known validation images, with `k = ceil(0.95 n)`. Accept scores at or below the threshold, including ties, for at least 95% acceptance. Calibrate each child scope independently. An image must pass both gates for a known subclass prediction, so end-to-end known acceptance can be lower.
4. **Recalibrate thresholds at each ρ and mask seed** using validation images masked to match the test condition. Full coverage is seed-independent and uses a single calibration per configuration.
5. **Masks are nested**: for a given image and seed, the patches visible at ρ=0.25 are a subset of those at 0.5, which are a subset of 1.0.
6. **Fixed random seeds** for masks, with the same seeds across paired comparisons. Also fix seeds for course holdout selection and head training.
7. **Evaluation holdouts stay out of training, validation, and zero-shot prompts.** This applies to unseen superclasses and their descendants as well as unseen subclasses of seen superclasses.
8. **No code or data from the CS 4995 project.** Only the coverage idea carries over (paragraphs → visible patches).

## 7. Plan

1. **Small mock test.** Use a deterministic fixture with all three novelty cases to check masking, routing, calibration, and metrics. Follow with a small course-data smoke test of the real pretrained wrappers. Use these runs to verify implementation behavior.
2. **Course subclass research.** Hold out selected subclasses within bird, dog, and reptile and reserve known validation from retained labels. Compare the two frozen backbones with flat and hierarchical heads, plus CLIP zero-shot, across MSP and energy, both child scoring scopes, and all three coverage levels.
3. **Course superclass research.** Hold out one entire superclass per rotation and rotate across all three. Retain seen and unseen subclass examples under the two known superclasses for parent novelty evaluation at full coverage. Use separate full-pool proxy folds to fit probability calibrators and measure labeled proxy performance.
4. **Full-view archive inference.** Select the model using labeled evidence, fit it on the complete known hierarchy with known validation reserved, and run it on the unlabeled archive.

## 8. Known limitations we accept up front

- **Occlusion is itself a distribution shift.** A coverage effect may partly reflect masking artifacts rather than "more evidence". Per-ρ recalibration helps, but coverage results must be interpreted with this caveat.
- **Superclasses with one known subclass.** Within-superclass MSP is always zero for images routed to such a branch, so that score cannot rank novelty within it.
- **Backbone comparison.** The frozen checkpoints differ in both pretraining data and objective. Results compare the checkpoints as a whole.
- **Pretraining overlap (our addition).** The supervised ViT saw ImageNet-1k labels, which include many dog, bird, and reptile classes, and CLIP's pretraining data is broad. Held-out labels may overlap with the backbone's pretraining data. We check and report overlap where pretraining labels are available.
- **Calibration limits.** Standard confidence calibration [1] adjusts confidence on average. Proxy folds route among two known superclasses and the final archive model routes among three, so assess proxy reliability and report the transfer limitation. A nested parent holdout inside a two-superclass research rotation leaves one known superclass and makes MSP constant.
- BREEDS [5] is a closely related subpopulation-shift benchmark. Our focus differs: we ask whether models *recognize* such failures as uncertain.

## 9. Non-goals

- Backbone fine-tuning or architecture search.
- New OOD detection methods beyond MSP/energy with global/within-superclass scope.

## 10. What a result looks like

- **RQ1 "yes"** if, for some configuration, SFR on unseen subclasses of seen superclasses rises as ρ goes from 0.25 to 1.0 after per-coverage recalibration, consistently across mask seeds. The full-coverage result is shared across seeds.
- **RQ2 "yes"** if scoring within `ŝ_K` lowers SFR compared with global scoring at the matched known-validation acceptance target. Compare both scopes on paired images from the same holdout split with the same backbone, head, score, coverage, and mask seed. AUROC provides complementary evidence about how well each score ranks unseen subclasses above seen ones.
- For both RQs, report attained known-validation acceptance rates and qualify SFR comparisons when the attained rates differ across conditions.
- Null or reversed results are valid findings and get reported as such.

## 11. Final report

Submit a NeurIPS-format PDF and the code needed to reproduce the experiments through Gradescope. The recommended length is 4–6 pages plus references. Include comprehensive methods, experiments, discussion of the results, and each team member's contributions. [Course project handout, §§1–2](<../Project Handout.pdf>)

The rubric weights Quality 40%, Clarity 30%, Originality 25%, and Significance 5%. Full Quality marks require at least one of an algorithm box, equations describing the model, or a theorem or formally stated conjecture. [Course project handout, §4](<../Project Handout.pdf>)

## References (from proposal)

[1] Guo et al., calibration, ICML 2017 · [2] Hendrycks & Gimpel, MSP baseline, ICLR 2017 · [3] Liu et al., energy OOD, NeurIPS 2020 · [4] Vaze et al., open-set recognition, ICLR 2022 · [5] Santurkar et al., BREEDS, ICLR 2021 · [6] Dosovitskiy et al., ViT, ICLR 2021 · [7] Radford et al., CLIP, ICML 2021 · [8] P. Raghunath, S. Go & J. Kim, "Silent failure propensity in multi-agent multi-hop QA systems", course project report, CS 4995 Machine Learning Security, Columbia University, 2026.
