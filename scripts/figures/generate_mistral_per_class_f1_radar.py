#!/usr/bin/env python3
"""Generate the Mistral-7B per-class F1 radar chart from final metrics."""

from __future__ import annotations

import json
from math import pi
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = ROOT / "results" / "mistral"
OUTPUT = ROOT / "figures" / "fig_10_mistral_per_class_f1.png"

CLASSES = ["Negative", "Neutral", "Positive"]


def load_f1(filename: str) -> list[float]:
    report = json.loads((METRICS_DIR / filename).read_text())["classification_report"]
    return [report[label]["f1-score"] for label in CLASSES]


def closed(values: list[float]) -> list[float]:
    return values + values[:1]


def main() -> None:
    series = [
        ("BSL", load_f1("Mistral_BSL_test_metrics.json"), "#7f8c8d", "o"),
        ("Canonical ENR", load_f1("Mistral_ENR_test_metrics.json"), "#c0392b", "^"),
        (
            "Selective canonical-signals",
            load_f1("Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_test_metrics.json"),
            "#2980b9",
            "D",
        ),
        (
            "Balanced selective ENR",
            load_f1("Mistral_ENR_BALANCED_test_metrics.json"),
            "#e67e22",
            "s",
        ),
    ]

    angles = [n / float(len(CLASSES)) * 2 * pi for n in range(len(CLASSES))]
    angles += angles[:1]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 17,
            "axes.edgecolor": "#1f1f1f",
            "axes.linewidth": 1.2,
        }
    )

    fig = plt.figure(figsize=(11.8, 10.8), dpi=300)
    ax = plt.subplot(111, polar=True)

    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(CLASSES, fontsize=18, fontweight="bold", color="#2c3e50")
    ax.set_ylim(0, 0.85)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8"], color="#707070", fontsize=13)
    ax.grid(color="#d5d8dc", linestyle="--", linewidth=1, alpha=0.65)

    for label, values, color, marker in series:
        ax.plot(
            angles,
            closed(values),
            color=color,
            linewidth=2.7,
            marker=marker,
            markersize=8,
            label=label,
        )
        ax.fill(angles, closed(values), color=color, alpha=0.07)

    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.42, 1.05),
        frameon=True,
        framealpha=0.95,
        edgecolor="#bdbdbd",
        fontsize=13,
    )
    fig.tight_layout(rect=[0.02, 0.02, 0.82, 0.98])
    fig.savefig(OUTPUT, bbox_inches="tight", pad_inches=0.25, facecolor="white")


if __name__ == "__main__":
    main()
