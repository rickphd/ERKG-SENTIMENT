#!/usr/bin/env python3
"""Generate the RF ENR ontology-feature importance figure from stored outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
IMPORTANCE_CSV = ROOT / "results" / "interpretability" / "rf_enr_ontology_importance_contrast.csv"
OUT = ROOT / "figures" / "fig_11_rf_ontology_feature_importance.png"

LABELS = {
    "ont_total_negativo_mentions": "total\n(negative)",
    "ont_InteligenciaArtificial_Negativo": "Artificial intelligence\n(Negative)",
    "ont_domain_density": "domain\n(density)",
    "ont_Robot_Negativo": "Robot\n(Negative)",
    "ont_total_positivo_mentions": "total\n(positive)",
    "ont_Etica_Negativo": "Ethics\n(Negative)",
    "ont_Innovacion_Positivo": "Innovation\n(Positive)",
    "ont_InteligenciaArtificial_Neutro": "Artificial intelligence\n(Neutral)",
    "ont_InteligenciaArtificial_Positivo": "Artificial intelligence\n(Positive)",
}


def display_label(name: str) -> str:
    if name in LABELS:
        return LABELS[name]
    return name.replace("ont_", "").replace("_", "\n")


def main() -> None:
    importance = pd.read_csv(IMPORTANCE_CSV).sort_values(
        "rf_internal_importance", ascending=False
    )
    names = importance["feature"].tolist()[::-1]
    values = importance["rf_internal_importance"].astype(float).tolist()[::-1]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 13,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 1.1,
        }
    )

    color = "#E74C3C"

    fig, ax = plt.subplots(figsize=(11.8667, 7.8633), dpi=300)
    y_positions = range(len(names))

    for y, name, value in zip(y_positions, names, values):
        ax.hlines(y=y, xmin=0, xmax=value, color=color, linewidth=2.5, alpha=0.8)
        ax.scatter(
            [value],
            [y],
            s=250,
            c=color,
            marker="o",
            edgecolor="white",
            linewidth=2,
            zorder=5,
        )
        ax.annotate(
            f"{value:.3f}",
            xy=(value, y),
            xytext=(14, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=12,
            fontweight="bold",
            color="#333333",
        )

    ax.set_xlabel("Random Forest relative importance", fontweight="bold", fontsize=12)
    ax.set_ylabel("")
    ax.set_yticks(list(y_positions))
    ax.set_yticklabels([display_label(name) for name in names], fontsize=12)
    ax.set_xlim(0, max(values) * 1.1)
    ax.xaxis.grid(True, linestyle="--", alpha=0.3)
    ax.yaxis.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="white",
            markerfacecolor=color,
            markersize=12,
            label="ANOVA-selected ontology variables",
        ),
    ]
    ax.legend(handles=legend_elements, loc="lower right", bbox_to_anchor=(0.93, 0.3), framealpha=0.95, fontsize=12)

    print("ontology_feature_importances:")
    for name, value in ontology_pairs:
        print(f"{name},{value:.6f}")
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.11, top=0.97)
    fig.savefig(OUT, dpi=300, facecolor="white", edgecolor="none")
    print(OUT)


if __name__ == "__main__":
    main()
