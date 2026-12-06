"""Regenerate every report figure, table and caption draft from saved course results.

Run ``python -m analysis.plots --results results/course``.
"""

import argparse
from collections.abc import Sequence
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from analysis.bootstrap import (  # noqa: E402
    BOOTSTRAP_SEED, COVERAGES, RESAMPLES, SCORES, SUPERCLASS_NAMES, Summary, backbone_label,
    build_summary, novel_subclass_ranking,
)

FULL_WIDTH = 5.5
HALF_WIDTH = 2.7
# Okabe-Ito colors, one per classifier setup in every figure.
SETUP_COLORS = {
    ("ViT", "flat"): "#0072B2",
    ("ViT", "hierarchical"): "#56B4E9",
    ("CLIP", "flat"): "#D55E00",
    ("CLIP", "hierarchical"): "#E69F00",
    ("CLIP", "clip-zero-shot"): "#009E73",
}
HEAD_LABELS = {"flat": "flat", "hierarchical": "hierarchical", "clip-zero-shot": "zero-shot"}
BACKBONE_LABELS = {"ViT": "Supervised ViT-B/16", "CLIP": "CLIP ViT-B/16"}
SCORE_LABELS = {"msp": "MSP", "energy": "energy"}
SCORE_STYLES = {"msp": "-", "energy": "--"}
SCOPE_LABELS = {"global": "global", "within-parent": "within"}
# An uninformative score accepts novel images at the known-validation acceptance target.
NO_INFORMATION_LEVEL = 0.95
COMPETITION_SETUP = ("torchvision:vit_b_16:IMAGENET1K_V1", "flat")
COMPETITION_SCORE = ("energy", "within-parent")


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5, "axes.linewidth": 0.6,
        "lines.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })


def setup_key(setup: tuple[str, str]) -> tuple[str, str]:
    return backbone_label(setup[0]), setup[1]


def setup_color(setup: tuple[str, str]) -> str:
    return SETUP_COLORS.get(setup_key(setup), "#000000")


def setup_label(setup: tuple[str, str]) -> str:
    backbone, head = setup_key(setup)
    return f"{backbone} {HEAD_LABELS.get(head, head)}"


def _save(fig, out: Path, name: str) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    for path in paths:
        fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return paths


def _panel_label(ax, text: str) -> None:
    ax.text(0.0, 1.02, text, transform=ax.transAxes, va="bottom", ha="left", fontsize=7)


def read_subclass_names(path: Path | None) -> dict[int, str]:
    """Display names from the course subclass mapping (columns index, class)."""
    if path is None:
        return {}
    with path.open(encoding="utf-8", newline="") as stream:
        return {int(row["index"]): row["class"] for row in csv.DictReader(stream)}


def subclass_label(subclass: int, names: dict[int, str]) -> str:
    return names.get(subclass, f"#{subclass}")


def fig_rq1_coverage(summary: Summary, out: Path) -> list[Path]:
    setups = summary.setups()
    backbones = sorted({backbone_label(setup[0]) for setup in setups}, key=["ViT", "CLIP"].index)
    fig, axes = plt.subplots(
        2, len(backbones), figsize=(FULL_WIDTH, 3.7), sharex=True, sharey="row",
        squeeze=False, layout="constrained",
    )
    x = [float(coverage) for coverage in COVERAGES]
    for column, backbone in enumerate(backbones):
        top, bottom = axes[0, column], axes[1, column]
        for setup in (setup for setup in setups if backbone_label(setup[0]) == backbone):
            color = setup_color(setup)
            for score in SCORES:
                cells = [summary.child_cell(setup, coverage, score, "global", "child_sfr") for coverage in COVERAGES]
                _line(top, x, cells, color, SCORE_STYLES[score])
            accuracy = [summary.child_cell(setup, coverage, "msp", "global", "routed_child_accuracy_a")
                        for coverage in COVERAGES]
            _line(bottom, x, accuracy, color, "-")
        top.axhline(NO_INFORMATION_LEVEL, color="0.6", linestyle=(0, (4, 3)), linewidth=0.8, zorder=0)
        if column == 0:
            top.text(0.25, NO_INFORMATION_LEVEL + 0.012, "no-information level (acceptance target)",
                     color="0.45", fontsize=6.5, va="bottom", ha="left")
        _panel_label(top, BACKBONE_LABELS.get(backbone, backbone))
        bottom.set_xlabel("Visible coverage ρ")
        bottom.set_xticks(x, ["0.25", "0.5", "1.0"])
    axes[0, 0].set_ylabel("Child SFR (global)")
    axes[1, 0].set_ylabel("Known-subclass acc. (A)")
    fig.legend(handles=_setup_handles(setups) + _score_handles(), loc="outside lower center", ncol=4, frameon=False)
    return _save(fig, out, "fig_rq1_coverage")


def _line(ax, x, cells, color, style) -> None:
    points = [cell.point for cell in cells]
    low, high = zip(*(cell.interval() for cell in cells))
    ax.plot(x, points, color=color, linestyle=style, marker="o", markersize=2.5)
    ax.fill_between(x, low, high, color=color, alpha=0.15, linewidth=0)


def _setup_handles(setups) -> list[Line2D]:
    return [Line2D([], [], color=setup_color(setup), label=setup_label(setup)) for setup in setups]


def _score_handles() -> list[Line2D]:
    return [Line2D([], [], color="0.3", linestyle=SCORE_STYLES[score], label=SCORE_LABELS[score]) for score in SCORES]


def fig_rq2_scope(summary: Summary, out: Path) -> list[Path]:
    rows = [(setup, score) for setup in summary.setups() for score in SCORES]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_WIDTH, 0.22 * len(rows) + 0.9), sharey=True, layout="constrained")
    positions = list(range(len(rows)))[::-1]
    for ax, metric, label in ((axes[0], "child_auroc", "Child AUROC (B vs. A)"), (axes[1], "child_sfr", "Child SFR")):
        for y, (setup, score) in zip(positions, rows):
            color = setup_color(setup)
            cells = {scope: summary.child_cell(setup, "1.0", score, scope, metric) for scope in ("global", "within-parent")}
            ax.plot([cells["global"].point, cells["within-parent"].point], [y + 0.13, y - 0.13],
                    color=color, linestyle=SCORE_STYLES[score], linewidth=0.8)
            for scope, offset, face in (("global", 0.13, "white"), ("within-parent", -0.13, color)):
                low, high = cells[scope].interval()
                point = cells[scope].point
                ax.errorbar(point, y + offset, xerr=[[point - low], [high - point]], fmt="o", markersize=3.5,
                            color=color, markerfacecolor=face, markeredgewidth=0.9, elinewidth=0.8, capsize=0)
        ax.set_xlabel(label)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(positions, [f"{setup_label(setup)} · {SCORE_LABELS[score]}" for setup, score in rows])
    handles = [
        Line2D([], [], marker="o", color="0.3", markerfacecolor="white", linestyle="none", label="global"),
        Line2D([], [], marker="o", color="0.3", linestyle="none", label="within superclass"),
    ] + _score_handles()
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False)
    return _save(fig, out, "fig_rq2_scope")


def fig_novel_subclass(summary: Summary, out: Path, names: dict[int, str]) -> list[Path]:
    ranking = novel_subclass_ranking(summary, COMPETITION_SETUP, *COMPETITION_SCORE)
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 0.17 * len(ranking) + 0.7), layout="constrained")
    positions = list(range(len(ranking)))[::-1]
    color = setup_color(COMPETITION_SETUP)
    ax.barh(positions, [row["sfr"] for row in ranking], color=color, height=0.7)
    for y, row in zip(positions, ranking):
        ax.text(row["sfr"] + 0.01, y, f"→ {subclass_label(row['routed_to'], names)} ({row['routed_share']:.0%})",
                va="center", fontsize=6.5)
    ax.set_yticks(positions, [
        f"{subclass_label(row['subclass'], names)} · {SUPERCLASS_NAMES.get(row['superclass'], row['superclass'])}"
        for row in ranking
    ])
    ax.set_xlim(0, 1.18)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Child SFR at ρ = 1.0 (ViT flat, within-superclass energy)")
    ax.grid(axis="y", visible=False)
    return _save(fig, out, "fig_novel_subclass")


def fig_unseen_superclass(summary: Summary, out: Path) -> list[Path]:
    setups = summary.parent_setups()
    held_out = summary.held_out_parents()
    fig, axes = plt.subplots(2, 1, figsize=(HALF_WIDTH, 3.4), sharex=True, layout="constrained")
    width = 0.8 / len(setups)
    for ax, metric, label in ((axes[0], "parent_sfr", "Superclass SFR"), (axes[1], "parent_auroc", "Superclass AUROC")):
        for index, setup in enumerate(setups):
            cells = [summary.parent_cell(setup, parent, metric) for parent in held_out]
            x = [group + (index - (len(setups) - 1) / 2) * width for group in range(len(held_out))]
            points = [cell.point for cell in cells]
            low, high = zip(*(cell.interval() for cell in cells))
            errors = [[p - lo for p, lo in zip(points, low)], [hi - p for p, hi in zip(points, high)]]
            ax.bar(x, points, width=width, color=setup_color(setup), yerr=errors,
                   error_kw={"elinewidth": 0.6, "capsize": 0}, label=setup_label(setup))
        ax.set_ylabel(label)
        ax.grid(axis="x", visible=False)
    axes[1].set_ylim(0.5, 1.0)  # chance level at the baseline
    axes[1].set_xticks(range(len(held_out)), [SUPERCLASS_NAMES.get(parent, str(parent)) for parent in held_out])
    axes[1].set_xlabel("Held-out superclass")
    fig.legend(handles=_setup_handles(setups), loc="outside lower center", ncol=2, frameon=False)
    return _save(fig, out, "fig_unseen_superclass")


def generate(results: Path, figures: Path, tables: Path, *, subclass_names: Path | None = None,
             resamples: int = RESAMPLES, seed: int = BOOTSTRAP_SEED) -> dict[str, list[Path]]:
    from analysis.captions import write_captions
    from analysis.tables import write_summary_csv, write_tables

    apply_style()
    summary = build_summary(results, resamples=resamples, seed=seed)
    names = read_subclass_names(subclass_names)
    outputs = {
        "fig_rq1_coverage": fig_rq1_coverage(summary, figures),
        "fig_rq2_scope": fig_rq2_scope(summary, figures),
        "fig_novel_subclass": fig_novel_subclass(summary, figures, names),
        "fig_unseen_superclass": fig_unseen_superclass(summary, figures),
        "tables": write_tables(summary, tables) + [write_summary_csv(summary, tables)],
        "captions": [write_captions(summary, figures / "captions.md", names)],
    }
    return outputs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/course"))
    parser.add_argument("--figures", type=Path, default=None, help="default: <results>/../figures")
    parser.add_argument("--tables", type=Path, default=None, help="default: <results>/../tables")
    parser.add_argument("--subclass-names", type=Path, default=None,
                        help="course subclass_mapping.csv; numeric IDs are shown without it")
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    figures = args.figures or args.results.parent / "figures"
    tables = args.tables or args.results.parent / "tables"
    outputs = generate(args.results, figures, tables, subclass_names=args.subclass_names,
                       resamples=args.resamples, seed=args.seed)
    for name, paths in outputs.items():
        print(f"{name}: {', '.join(str(path) for path in paths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
