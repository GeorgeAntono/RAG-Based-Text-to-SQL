"""Draw a success-rate diagram using the supplied Fawaz et al. layout.

Spider gold-error IDs are excluded by split from both recall and execution.
Run from the repository root with ``python -m analysis.mcnemar.critical_difference_fawaz``.
"""

# Adapted from code by Hassan Ismail Fawaz, Germain Forestier, Jonathan Weber,
# Lhassane Idoumghar, and Pierre-Alain Muller.
# License: GPL3

from __future__ import annotations

import argparse
import math
from itertools import combinations
from pathlib import Path

import pandas as pd
from matplotlib import rcParams
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from analysis.mcnemar.mcnemar_rag_sqlmonitor import (
    ANALYSIS_PAIRS,
    RETRIEVAL_COLORS,
    get_analysis_artifacts,
    get_experiment_label,
)
from utils.gold_execution import exclude_gold_errors


def form_cliques(pvalues: pd.DataFrame, alpha: float = 0.05) -> list[frozenset[str]]:
    """Find maximal groups with no significant pairwise differences."""
    cliques = []
    for size in range(len(pvalues), 1, -1):
        for methods in combinations(pvalues.index, size):
            group = frozenset(methods)
            if any(group <= clique for clique in cliques):
                continue
            if all(pvalues.loc[left, right] > alpha for left, right in combinations(methods, 2)):
                cliques.append(group)

    return cliques


def graph_success_rates(
    outcomes: pd.DataFrame,
    metric_label: str,
    *,
    adjusted_pvalues: pd.DataFrame,
    font_size: float = 10,
    axis_width: float = 4.5,
    title: str | None = None,
) -> Figure:
    """Draw rates and groups using the calling analysis's adjusted pairwise tests."""
    if {"split", "idx"}.issubset(outcomes.index.names):
        questions = outcomes.index.to_frame(index=False)
        retained = exclude_gold_errors(questions, questions["split"].str.upper())
        outcomes = outcomes.iloc[retained.index]

    if outcomes.empty:
        raise ValueError("No paired outcomes remain to plot.")

    rates = outcomes.mean().sort_values(ascending=False, kind="stable")
    # Expand the zoom to the next lower tenth if a method would fall outside it.
    lowest_decile = min(5, math.floor(10 * rates.min()))
    rate_span = 1 - lowest_decile / 10
    names = {method: get_experiment_label(method) for method in rates.index}
    values = {method: f"{metric_label} {rate:.3f}" for method, rate in rates.items()}
    cliques = form_cliques(adjusted_pvalues.loc[outcomes.columns, outcomes.columns])

    method_font = FontProperties(family=["Times New Roman", "Times New Roman"], size=font_size)
    value_font = method_font.copy()
    value_font.set_size(max(4, font_size - 3))
    label_width = max(
        TextPath((0, 0), label, prop=font).get_extents().width / 72
        for labels, font in ((names, method_font), (values, value_font))
        for label in labels.values()
    )

    # Use the same physical units for text gutters, the scale, and label rows.
    gutter = label_width + 0.35
    width = 2 * gutter + axis_width
    axis_y = 0.36
    if title:
        axis_y += (font_size + 14) / 72
    value_offset = (font_size / 2 + value_font.get_size() / 2 + 2) / 72
    row_spacing = value_offset + (font_size / 2 + value_font.get_size() / 2 + 5) / 72
    first_label_y = axis_y + max(0.38, 0.20 + 0.10 * len(cliques))
    rows = math.ceil(len(rates) / 2)
    height = first_label_y + (rows - 1) * row_spacing + value_offset + 0.16

    fig = Figure(figsize=(width, height), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    axis_left, axis_right = gutter, width - gutter
    ax.plot([axis_left, axis_right], [axis_y, axis_y], color="black", linewidth=1.5)

    for tick in range(20, 2 * lowest_decile - 1, -1):
        rate = tick / 20
        x = axis_left + (1 - rate) / rate_span * axis_width
        tick_height = 0.08 if tick % 2 == 0 else 0.04
        ax.plot([x, x], [axis_y, axis_y - tick_height], color="black", linewidth=1)
        if tick % 2 == 0:
            ax.text(x, axis_y - tick_height - 0.04, f"{rate:.1f}",
                    ha="center", va="bottom", fontproperties=value_font)

    positions = axis_left + (1 - rates) / rate_span * axis_width
    colors = rcParams["axes.prop_cycle"].by_key()["color"]
    for index, method in enumerate(rates.index):
        on_left = index < rows
        edge = axis_left if on_left else axis_right
        text_x = edge - 0.14 if on_left else edge + 0.14
        align = "right" if on_left else "left"
        row = index if on_left else len(rates) - index - 1
        y = first_label_y + row * row_spacing
        x = positions[method]
        color_index = index if on_left else rows + row
        color = RETRIEVAL_COLORS.get(method, colors[color_index % len(colors)])

        ax.plot([x, x, edge], [axis_y, y, y], color=color, linewidth=1.2)
        ax.text(text_x, y, names[method], color=color, ha=align, va="center",
                fontproperties=method_font)
        ax.text(text_x, y + value_offset, values[method], color="#444444",
                ha=align, va="center", fontproperties=value_font)

    for index, clique in enumerate(cliques):
        span = positions.loc[list(clique)]
        y = axis_y + 0.14 + 0.10 * index
        ax.plot([span.min(), span.max()], [y, y], color="black", linewidth=3,
                solid_capstyle="round", zorder=3)

    if title:
        title_font = method_font.copy()
        title_font.set_size(font_size + 2)
        ax.text(width / 2, 0.10, title, ha="center", va="top", fontproperties=title_font)

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", choices=ANALYSIS_PAIRS, default="stepwise")
    parser.add_argument("--font-size", type=float, default=14, help="Method label size in points")
    parser.add_argument("--axis-width", type=float, default=5, help="Scale width in inches")
    parser.add_argument("--show-titles", action="store_true", help="Add a metric title above each plot")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/critical_difference_fawaz"))
    args = parser.parse_args()
    if not math.isfinite(args.font_size) or args.font_size < 6:
        parser.error("--font-size must be at least 6 points")
    if not math.isfinite(args.axis_width) or args.axis_width <= 0:
        parser.error("--axis-width must be positive")

    results = get_analysis_artifacts(args.analysis)["cd_results_by_metric"]
    for metric, label, title in (
        ("complete_recall", "Recall", "Complete Recall"),
        ("execution", "Execution", "Execution Accuracy"),
    ):
        result = results[metric]
        if result is None:
            print(f"No shared questions for {title}.")
            continue

        fig = graph_success_rates(
            result["df_wide"],
            label,
            adjusted_pvalues=result["pvals"],
            font_size=args.font_size,
            axis_width=args.axis_width,
            title=title if args.show_titles else None,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for suffix in ("pdf", "png"):
            path = args.output_dir / f"{args.analysis}_{metric}_fawaz.{suffix}"
            fig.savefig(path, dpi=300)
            print(path.resolve())


if __name__ == "__main__":
    main()
