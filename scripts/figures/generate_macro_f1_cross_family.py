#!/usr/bin/env python3
"""Regenerate the cross-family Macro-F1 figure using the original visual format."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch


ROOT = Path(__file__).resolve().parents[2]
MISTRAL = ROOT / "results" / "mistral"
ANOVA = ROOT / "results" / "anova_revalidation" / "metrics"
OUT = ROOT / "figures" / "fig_8_macro_f1_cross_family.png"

MODELS = ["LR", "RF", "XGB", "CNN1D", "Mistral-7B"]
FAMILIES = [("Classical ML", 0, 2), ("Deep Learning", 3, 3), ("LLM", 4, 4)]


def load_macro(model: str, condition: str) -> float:
    if model == "Mistral-7B":
        filename = "Mistral_BSL_test_metrics.json" if condition == "BSL" else "Mistral_ENR_BALANCED_test_metrics.json"
        return json.loads((MISTRAL / filename).read_text())["macro_f1"]
    return json.loads((ANOVA / f"{model}_{condition}_seed42_test_metrics_v2.json").read_text())["macro_f1"]


def rounded_bar(ax, x: float, height: float, width: float, *, face: str, edge: str, bottom: float = 0.45) -> None:
    patch = FancyBboxPatch(
        (x - width / 2, bottom),
        width,
        height - bottom,
        boxstyle="round,pad=0,rounding_size=0.002",
        linewidth=2.2,
        edgecolor=edge,
        facecolor=face,
        mutation_aspect=1.0,
    )
    ax.add_patch(patch)


def main() -> None:
    bsl = [load_macro(model, "BSL") for model in MODELS]
    enr = [load_macro(model, "ENR") for model in MODELS]
    delta_pct = [(e - b) / b * 100 for b, e in zip(bsl, enr)]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 18,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 2.0,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )

    fig, ax = plt.subplots(figsize=(15, 7), dpi=300)
    x = np.array([0, 1.55, 3.10, 5.10, 6.95])
    width = 0.34
    bsl_color, bsl_edge = "#3b9bd6", "#1e6fa3"
    enr_color, enr_edge = "#e94b3f", "#b9342b"

    for xi, value in zip(x, bsl):
        rounded_bar(ax, xi - width / 1.35, value, width, face=bsl_color, edge=bsl_edge)
        ax.text(xi - width / 1.35, value + 0.0035, f"{value:.4f}", ha="center", va="bottom",
                color=bsl_color, fontsize=14, fontweight="bold")
    for xi, value in zip(x, enr):
        rounded_bar(ax, xi + width / 1.35, value, width, face=enr_color, edge=enr_edge)
        ax.text(xi + width / 1.35, value + 0.0035, f"{value:.4f}", ha="center", va="bottom",
                color=enr_color, fontsize=14, fontweight="bold")

    ax.set_ylim(0.45, 0.61)
    ax.set_xlim(-0.85, 7.85)
    ax.set_yticks([0.45, 0.50, 0.55, 0.60])
    ax.set_ylabel("Macro-F1", fontsize=20, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=18, fontweight="bold")
    ax.tick_params(axis="x", pad=18)
    ax.tick_params(axis="y", pad=8)
    ax.yaxis.grid(True, linestyle=(0, (7, 7)), linewidth=1.4, color="#d9d9d9")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for boundary in [4.25, 6.05]:
        ax.axvline(boundary, ymin=-0.23, ymax=0.985, color="#9d9d9d", linewidth=1.8, clip_on=False)

    for name, start, end in FAMILIES:
        x0 = x[start] - 0.42
        x1 = x[end] + 0.42
        y = -0.24
        ax.plot([x0, x0, x1, x1], [y, y + 0.02, y + 0.02, y], transform=ax.get_xaxis_transform(),
                color="#222222", linewidth=1.8, clip_on=False)
        ax.text((x0 + x1) / 2, -0.29, name, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=15, fontweight="bold", color="#2c3e50")

    for xi, delta in zip(x, delta_pct):
        color = "#27ae60" if delta >= 0 else "#c0392b"
        ax.text(xi, -0.14, f"{delta:+.2f}%", transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=13, fontweight="bold", color=color)

    legend = ax.legend(
        handles=[
            Patch(facecolor=bsl_color, edgecolor=bsl_edge, linewidth=2, label="BSL"),
            Patch(facecolor=enr_color, edgecolor=enr_edge, linewidth=2, label="ENR"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.98, 0.92),
        frameon=True,
        fontsize=17,
        ncol=2,
    )
    legend.get_frame().set_edgecolor("#9d9d9d")
    legend.get_frame().set_linewidth(1.8)
    legend.get_frame().set_facecolor("white")

    fig.subplots_adjust(left=0.08, right=0.99, top=0.96, bottom=0.28)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
