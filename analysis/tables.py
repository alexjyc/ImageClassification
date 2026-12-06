"""LaTeX tables (booktabs) and a traceable CSV of every bootstrap estimate."""

import csv
from pathlib import Path

from analysis.bootstrap import COVERAGES, SCOPES, SCORES, Summary, backbone_label

HEAD_NAMES = {"flat": "flat", "hierarchical": "hier.", "clip-zero-shot": "zero-shot"}
SCORE_NAMES = {"msp": "MSP", "energy": "Energy"}
SCOPE_NAMES = {"global": "global", "within-parent": "within"}


def _setup_name(setup) -> str:
    return f"{backbone_label(setup[0])} {HEAD_NAMES.get(setup[1], setup[1])}"


def _bold_best(values: list[float | None], higher_is_better: bool, fmt) -> list[str]:
    present = [value for value in values if value is not None]
    best = (max if higher_is_better else min)(present) if present else None
    cells = []
    for value in values:
        if value is None:
            cells.append("")
        elif round(value, 6) == round(best, 6):
            cells.append(f"\\textbf{{{fmt(value)}}}")
        else:
            cells.append(fmt(value))
    return cells


def percent(value: float) -> str:
    return f"{100 * value:.1f}"


def decimal(value: float) -> str:
    return f"{value:.3f}"


def main_results(summary: Summary) -> str:
    """Full-view results, mean across the three subclass holdout splits."""
    rows, columns = [], {name: [] for name in ("sup_a", "sup_b", "sub_a", "auroc", "sfr")}
    for setup in summary.setups():
        first = True
        for score in SCORES:
            for scope in SCOPES:
                rows.append((setup, score, scope, first))
                cell = lambda metric: summary.child_cell(setup, "1.0", score, scope, metric).point  # noqa: E731
                # Closed-set accuracy does not depend on the novelty score or scope.
                columns["sup_a"].append(cell("parent_accuracy_a") if first else None)
                columns["sup_b"].append(cell("parent_accuracy_b") if first else None)
                columns["sub_a"].append(cell("routed_child_accuracy_a") if first else None)
                columns["auroc"].append(cell("child_auroc"))
                columns["sfr"].append(cell("child_sfr"))
                first = False
    formatted = {
        "sup_a": _bold_best(columns["sup_a"], True, percent),
        "sup_b": _bold_best(columns["sup_b"], True, percent),
        "sub_a": _bold_best(columns["sub_a"], True, percent),
        "auroc": _bold_best(columns["auroc"], True, decimal),
        "sfr": _bold_best(columns["sfr"], False, percent),
    }
    lines = [
        r"\begin{tabular}{lllrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Superclass acc. (\%)} & Subclass acc. (\%) & & \\",
        r"\cmidrule(lr){4-5} \cmidrule(lr){6-6}",
        r"Setup & Score & Scope & Known (A) & Novel sub. (B) & Known (A) & AUROC $\uparrow$ & SFR (\%) $\downarrow$ \\",
        r"\midrule",
    ]
    previous = None
    for index, (setup, score, scope, first) in enumerate(rows):
        if previous is not None and setup != previous:
            lines.append(r"\midrule")
        previous = setup
        name = _setup_name(setup) if first else ""
        values = " & ".join(formatted[column][index] for column in ("sup_a", "sup_b", "sub_a", "auroc", "sfr"))
        lines.append(f"{name} & {SCORE_NAMES[score]} & {SCOPE_NAMES[scope]} & {values} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def coverage_results(summary: Summary) -> str:
    """Global-scope SFR and AUROC per coverage, seed-averaged, mean across splits."""
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{3}{c}{SFR (\%) $\downarrow$} & \multicolumn{3}{c}{AUROC $\uparrow$} \\",
        r"\cmidrule(lr){3-5} \cmidrule(lr){6-8}",
        "Setup & Score & " + " & ".join(f"$\\rho={c}$" for c in COVERAGES) + " & "
        + " & ".join(f"$\\rho={c}$" for c in COVERAGES) + r" \\",
        r"\midrule",
    ]
    for setup in summary.setups():
        for index, score in enumerate(SCORES):
            sfr = [percent(summary.child_cell(setup, c, score, "global", "child_sfr").point) for c in COVERAGES]
            auroc = [decimal(summary.child_cell(setup, c, score, "global", "child_auroc").point) for c in COVERAGES]
            name = _setup_name(setup) if index == 0 else ""
            lines.append(f"{name} & {SCORE_NAMES[score]} & " + " & ".join(sfr + auroc) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def write_tables(summary: Summary, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / "main_results.tex", out / "coverage_results.tex"]
    paths[0].write_text(main_results(summary), encoding="utf-8")
    paths[1].write_text(coverage_results(summary), encoding="utf-8")
    return paths


def write_summary_csv(summary: Summary, out: Path) -> Path:
    """Every plotted subclass and superclass estimate with its 95% bootstrap interval."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "bootstrap_estimates.csv"
    fields = ["experiment", "backbone", "classifier", "score", "scope", "coverage", "held_out_superclass",
              "metric", "mean", "ci_low", "ci_high", "split_min", "split_max"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for setup in summary.setups():
            for score in SCORES:
                for scope in SCOPES:
                    for coverage in COVERAGES:
                        for metric in ("child_sfr", "child_auroc", "routed_child_accuracy_a",
                                       "parent_accuracy_a", "parent_accuracy_b"):
                            estimate = summary.child_cell(setup, coverage, score, scope, metric)
                            low, high = estimate.interval()
                            split_min, split_max = summary.child_range(setup, coverage, score, scope, metric)
                            writer.writerow({
                                "experiment": "subclass", "backbone": setup[0], "classifier": setup[1],
                                "score": score, "scope": scope, "coverage": coverage, "held_out_superclass": "",
                                "metric": metric, "mean": estimate.point, "ci_low": low, "ci_high": high,
                                "split_min": split_min, "split_max": split_max,
                            })
        for setup in summary.parent_setups():
            for parent in summary.held_out_parents():
                for metric in ("parent_sfr", "parent_auroc", "parent_accuracy_a", "parent_accuracy_b"):
                    estimate = summary.parent_cell(setup, parent, metric)
                    low, high = estimate.interval()
                    writer.writerow({
                        "experiment": "superclass", "backbone": setup[0], "classifier": setup[1],
                        "score": "msp", "scope": "global", "coverage": "1.0", "held_out_superclass": parent,
                        "metric": metric, "mean": estimate.point, "ci_low": low, "ci_high": high,
                        "split_min": estimate.point, "split_max": estimate.point,
                    })
    return path
