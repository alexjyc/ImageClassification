"""Draft factual captions with the key numbers behind each figure and table."""

from pathlib import Path

from analysis.bootstrap import (
    COVERAGES, SCORES, SUPERCLASS_NAMES, Estimate, Summary, mean_estimate, novel_subclass_ranking,
)
from analysis.plots import COMPETITION_SCORE, COMPETITION_SETUP, SCORE_LABELS, setup_label, subclass_label

SETUP, COVERAGE, SEED, SCORE, SCOPE = 1, 2, 3, 4, 5


def points(estimate: Estimate) -> str:
    low, high = estimate.interval()
    return f"{100 * estimate.point:+.1f} points (95% CI [{100 * low:+.1f}, {100 * high:+.1f}])"


def rate(estimate: Estimate) -> str:
    low, high = estimate.interval()
    return f"{100 * estimate.point:.1f}% [{100 * low:.1f}, {100 * high:.1f}]"


def auc(estimate: Estimate) -> str:
    low, high = estimate.interval()
    return f"{estimate.point:.3f} [{low:.3f}, {high:.3f}]"


def auc_delta(estimate: Estimate) -> str:
    low, high = estimate.interval()
    return f"{estimate.point:+.3f} (95% CI [{low:+.3f}, {high:+.3f}])"


def direction_counts(deltas: list[Estimate]) -> tuple[int, int, int]:
    above = sum(delta.interval()[0] > 0 for delta in deltas)
    below = sum(delta.interval()[1] < 0 for delta in deltas)
    return above, len(deltas) - above - below, below


def _rows(summary: Summary) -> list[tuple]:
    return [(setup, score) for setup in summary.setups() for score in SCORES]


def rq1_section(summary: Summary) -> list[str]:
    lines = ["## Figure 1: `fig_rq1_coverage`", ""]
    lines.append(
        "Child silent-failure rate (SFR, fraction of held-out-subclass images accepted by the child gate) versus "
        "visible coverage ρ under patch occlusion, global scope. Thresholds are recalibrated on equally masked known "
        "validation images at every ρ and mask seed. Lines show the mean over three subclass holdout splits after "
        "averaging the three mask seeds at ρ < 1; bands are 95% paired image-level bootstrap intervals. The lower "
        "row shows routed known-subclass accuracy on cohort A, which does not depend on the novelty score. A score "
        "that carries no novelty information accepts about 95% of novel images, the known-validation acceptance target "
        "(dashed gray line). SFR as defined here equals the false-positive rate at 95% known-validation acceptance "
        "(FPR95): the fraction of novel images accepted when the threshold accepts 95% of known validation images."
    )
    lines.append("")
    for low in ("0.25", "0.5"):
        deltas, auroc = [], []
        for setup, score in _rows(summary):
            deltas.append(summary.child_cell(setup, "1.0", score, "global", "child_sfr")
                          - summary.child_cell(setup, low, score, "global", "child_sfr"))
            auroc.append(summary.child_cell(setup, "1.0", score, "global", "child_auroc")
                         - summary.child_cell(setup, low, score, "global", "child_auroc"))
        above, neither, below = direction_counts(deltas)
        lines.append(
            f"- ρ = 1.0 minus ρ = {low}, averaged over the {len(deltas)} setup × score lines: SFR "
            f"{points(mean_estimate(deltas))}; AUROC {auc_delta(mean_estimate(auroc))}. SFR rose with a CI above "
            f"zero in {above} lines, fell with a CI below zero in {below}, and the CI included zero in {neither}."
        )
    both = [summary.child_cell(setup, "1.0", score, scope, "child_sfr")
            - summary.child_cell(setup, "0.25", score, scope, "child_sfr")
            for setup, score in _rows(summary) for scope in ("global", "within-parent")]
    lines.append(f"- Including both scopes (20 lines), ρ = 1.0 minus 0.25 SFR is {points(mean_estimate(both))}.")
    lines.append("- Per line, ρ = 1.0 minus 0.25 (global):")
    for setup, score in _rows(summary):
        delta = (summary.child_cell(setup, "1.0", score, "global", "child_sfr")
                 - summary.child_cell(setup, "0.25", score, "global", "child_sfr"))
        lines.append(f"  - {setup_label(setup)} · {SCORE_LABELS[score]}: {points(delta)}")
    accuracy = [(setup, [summary.child_cell(setup, c, "msp", "global", "routed_child_accuracy_a") for c in COVERAGES])
                for setup in summary.setups()]
    lines.append("- Known-subclass accuracy on A at ρ = 0.25 → 0.5 → 1.0: " + "; ".join(
        f"{setup_label(setup)} " + " → ".join(f"{100 * cell.point:.1f}%" for cell in cells)
        for setup, cells in accuracy) + ".")
    unequal, total = summary.acceptance_mismatches({COVERAGE: "0.25", SCOPE: "global"}, {COVERAGE: "1.0", SEED: ""})
    lines.append(f"- Attained known-validation child acceptance differed between ρ = 0.25 and 1.0 in {unequal} of "
                 f"{total} paired split/seed/setup/score cells (global scope).")
    lines.append("")
    return lines


def rq2_section(summary: Summary) -> list[str]:
    lines = ["## Figure 2: `fig_rq2_scope`", ""]
    lines.append(
        "Global versus within-superclass child scoring at ρ = 1.0. Left: child AUROC (held-out subclasses B versus "
        "known subclasses A); right: child SFR. Open markers are global scoring, filled markers within-superclass "
        "scoring with the same routed superclass; solid connectors are MSP and dashed connectors energy. Each scope "
        "has its own threshold at the same 95% known-validation acceptance target. Points are means over the three "
        "subclass holdout splits with 95% paired image-level bootstrap intervals."
    )
    lines.append("")
    for coverage in COVERAGES:
        sfr, auroc = [], []
        for setup, score in _rows(summary):
            sfr.append(summary.child_cell(setup, coverage, score, "within-parent", "child_sfr")
                       - summary.child_cell(setup, coverage, score, "global", "child_sfr"))
            auroc.append(summary.child_cell(setup, coverage, score, "within-parent", "child_auroc")
                         - summary.child_cell(setup, coverage, score, "global", "child_auroc"))
        above, neither, below = direction_counts(sfr)
        lines.append(
            f"- ρ = {coverage}, within minus global, averaged over {len(sfr)} setup × score rows: SFR "
            f"{points(mean_estimate(sfr))}; AUROC {auc_delta(mean_estimate(auroc))}. Within-superclass SFR was "
            f"higher with a CI above zero in {above} rows, lower with a CI below zero in {below}, and the CI included "
            f"zero in {neither}."
        )
    lines.append("- Per row at ρ = 1.0 (within minus global):")
    for setup, score in _rows(summary):
        sfr = (summary.child_cell(setup, "1.0", score, "within-parent", "child_sfr")
               - summary.child_cell(setup, "1.0", score, "global", "child_sfr"))
        auroc = (summary.child_cell(setup, "1.0", score, "within-parent", "child_auroc")
                 - summary.child_cell(setup, "1.0", score, "global", "child_auroc"))
        lines.append(f"  - {setup_label(setup)} · {SCORE_LABELS[score]}: SFR {points(sfr)}; AUROC {auc_delta(auroc)}")
    unequal, total = summary.acceptance_mismatches(
        {SCOPE: "global"}, {SCOPE: "within-parent"}
    )
    lines.append(f"- Attained known-validation child acceptance differed between scopes in {unequal} of {total} "
                 "paired cells across all coverages and seeds.")
    lines.append("")
    return lines


def novel_section(summary: Summary, names: dict[int, str]) -> list[str]:
    ranking = novel_subclass_ranking(summary, COMPETITION_SETUP, *COMPETITION_SCORE)
    overall = summary.child_cell(COMPETITION_SETUP, "1.0", *COMPETITION_SCORE, "child_sfr")
    lines = ["## Figure 3: `fig_novel_subclass`", ""]
    lines.append(
        f"Child SFR at ρ = 1.0 for each of the {len(ranking)} held-out subclasses (six per subclass holdout split), "
        "for the supervised ViT-B/16 flat head with within-superclass energy. This setup is the one used for the "
        "final archive predictions. It was selected by held-out proxy cross-entropy on separate folds, with research "
        "SFR only as an unused tie-breaker, so it was not chosen for its performance in this figure. Each bar is "
        "annotated with the known subclass to which the routed prediction most often maps and that share of the "
        "subclass's images. The ranking is descriptive."
    )
    lines.append("")
    lines.append(f"- Overall child SFR for this setup at ρ = 1.0: {rate(overall)}.")
    lines.append(f"- Per-subclass SFR ranges from {100 * ranking[-1]['sfr']:.1f}% to {100 * ranking[0]['sfr']:.1f}%; "
                 f"{sum(row['sfr'] > 0.5 for row in ranking)} of {len(ranking)} subclasses exceed 50%.")
    lines.append("- Highest SFR: " + "; ".join(
        f"{subclass_label(row['subclass'], names)} ({SUPERCLASS_NAMES.get(row['superclass'], row['superclass'])}, "
        f"{row['images']} images) {100 * row['sfr']:.1f}%, mostly routed to "
        f"{subclass_label(row['routed_to'], names)} ({row['routed_share']:.0%})"
        for row in ranking[:3]) + ".")
    lines.append("")
    return lines


def superclass_section(summary: Summary) -> list[str]:
    lines = ["## Figure 4: `fig_unseen_superclass`", ""]
    lines.append(
        "Superclass novelty when one entire superclass is held out (one rotation per superclass, ρ = 1.0, superclass "
        "MSP gate at 95% known-validation acceptance). Top: superclass SFR, the fraction of held-out-superclass images "
        "accepted as a known superclass. Bottom: superclass AUROC (held-out superclass versus retained A and B); its axis starts at chance (0.5). Each "
        "rotation is a single run, so intervals are 95% image-level bootstrap intervals within that run."
    )
    lines.append("")
    for setup in summary.parent_setups():
        parts = []
        for parent in summary.held_out_parents():
            name = SUPERCLASS_NAMES.get(parent, str(parent))
            parts.append(f"{name} SFR {rate(summary.parent_cell(setup, parent, 'parent_sfr'))}, "
                         f"AUROC {auc(summary.parent_cell(setup, parent, 'parent_auroc'))}")
        lines.append(f"- {setup_label(setup)}: " + "; ".join(parts) + ".")
    lines.append("")
    return lines


def tables_section(summary: Summary) -> list[str]:
    full = [(setup, score, scope, summary.child_cell(setup, "1.0", score, scope, "child_auroc"),
             summary.child_cell(setup, "1.0", score, scope, "child_sfr"))
            for setup, score in _rows(summary) for scope in ("global", "within-parent")]
    best_auroc = max(full, key=lambda row: row[3].point)
    best_sfr = min(full, key=lambda row: row[4].point)
    describe = lambda row: f"{setup_label(row[0])} · {SCORE_LABELS[row[1]]} · {row[2]}"  # noqa: E731
    return [
        "## Table 1: `main_results.tex`", "",
        "Full-view (ρ = 1.0) results on the subclass holdout splits, mean of three splits. Superclass accuracy is "
        "routing accuracy before either novelty gate on known-subclass images (A) and on held-out-subclass images of "
        "a seen superclass (B); subclass accuracy is routed known-subclass accuracy on A. These closed-set accuracies "
        "do not depend on the novelty score or scope and are listed once per setup. Bold marks the best value per "
        "column (lowest for SFR). SFR as defined here equals the false-positive rate at 95% known-validation "
        "acceptance (FPR95).", "",
        f"- Highest AUROC: {describe(best_auroc)}, {auc(best_auroc[3])}.",
        f"- Lowest SFR: {describe(best_sfr)}, {rate(best_sfr[4])}.", "",
        "## Table 2: `coverage_results.tex`", "",
        "Global-scope child SFR and AUROC at each coverage under patch occlusion, averaged over mask seeds at ρ < 1 and "
        "then over the three subclass holdout splits. Intervals for every cell are in `bootstrap_estimates.csv`.", "",
    ]


LIMITATIONS = [
    "## Limitations", "",
    "- **The intervals reflect image sampling only.** They resample evaluation images within each split. They do not "
    "capture which subclasses happened to be held out: with only three holdout splits, the variation across subclass "
    "choices cannot be estimated reliably. The per-split range is listed in `bootstrap_estimates.csv` as a rough guide.",
    "- **Thresholds are held fixed.** Each bootstrap resample reuses the saved known-validation threshold, so "
    "uncertainty in the threshold itself is not included and the intervals are somewhat narrower than a full "
    "recalibration bootstrap would give.",
    "- **The novel-subclass ranking is descriptive.** Each held-out subclass contributes 49–102 images, the "
    "ranking comes from one classifier setup, and no correlation or significance test is attached to it.",
    "- **Occlusion is itself a distribution shift.** Coverage effects describe behavior under patch occlusion, "
    "not the effect of more evidence in general.",
    "",
]


def write_captions(summary: Summary, path: Path, names: dict[int, str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "# Figure and table captions (draft)", "",
        f"Generated by `python -m analysis.plots`. Bootstrap: {summary.resamples} resamples, seed {summary.seed}, "
        "evaluation images resampled within each split, stratified into known and novel images, shared across all "
        "conditions of a split so that comparisons are paired. Means are taken across the three splits; intervals are "
        "the 2.5th and 97.5th percentiles of the bootstrap distribution of that mean. \"Points\" are percentage points.",
        "",
    ]
    lines = (header + rq1_section(summary) + rq2_section(summary) + novel_section(summary, names)
             + superclass_section(summary) + tables_section(summary) + LIMITATIONS)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
