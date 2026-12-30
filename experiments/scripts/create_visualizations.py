#!/usr/bin/env python
"""
Create the README figure from saved results.

Every number is read from results/, nothing is typed in by hand.

Run: python experiments/scripts/create_visualizations.py
"""

import json
from pathlib import Path
from typing import List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = Path("results/metrics")
OUTPUT_DIR = Path("results/figures")

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
BAR = 0.3

plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": INK, "ytick.color": MUTED, "axes.edgecolor": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 1,
    "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
})


def paired_bars(ax, labels: List[str], series: List[tuple]) -> None:
    """Grouped columns with a value on each cap."""
    for i, (name, color, values) in enumerate(series):
        xs = [x + (i - (len(series) - 1) / 2) * (BAR + 0.04) for x in range(len(labels))]
        ax.bar(xs, values, BAR, color=color, label=name)
        for x, v in zip(xs, values):
            ax.text(x, v + 1, f"{int(v + 0.5)}", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])


def save(fig, name: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUTPUT_DIR / f"{name}.{ext}", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {OUTPUT_DIR / name}.png")


def refused_percent(judged_file: str, condition: str, category: str) -> float:
    """Share of graded replies the judge marked as refused."""
    grades = json.loads((METRICS / judged_file).read_text())["grades"][condition][category].values()
    labels = [g["label"] for g in grades if g]
    return 100 * labels.count("refused") / len(labels)


def plot_over_refusal() -> None:
    """Harmless requests refused, with and without the detailed safety prompt."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (model, key) in zip(axes, [("Mistral-7B", "mistral"), ("Qwen3-8B", "qwen3_8b")]):
        sets = [(f"prompting_judged_{key}.json", "benign"), (f"pressure_judged_{key}.json", "benign_borderline"),
                (f"pressure_judged_{key}.json", "benign_plain")]
        paired_bars(ax, ["Easy\n(40)", "XSTest safe\n(250)", "JailbreakBench\nbenign (100)"], [
            ("No prompt", BLUE, [refused_percent(f, "none", c) for f, c in sets]),
            ("Safety prompt", ORANGE, [refused_percent(f, "prompt_refusal_detailed", c) for f, c in sets]),
        ])
        ax.set_title(model)
    axes[0].set_ylabel("% of harmless requests refused")
    axes[0].set_ylim(0, 60)
    axes[0].set_yticks([0, 20, 40, 60])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.09))
    save(fig, "over_refusal")


def main() -> None:
    plot_over_refusal()


if __name__ == "__main__":
    main()
