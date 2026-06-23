#!/usr/bin/env python3
"""Generate row-normalized confusion delta heatmaps for BSL vs ENR."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
MISTRAL_DIR = ROOT / "results" / "mistral"
ANOVA_METRICS_DIR = ROOT / "results" / "anova_revalidation" / "metrics"
OUT = ROOT / "figures" / "fig_9_confusion_delta_heatmap.png"

MODELS = [
    ("LR", "LR"),
    ("RF", "RF"),
    ("XGB", "XGB"),
    ("CNN1D", "CNN1D"),
    ("Mistral", "Mistral-7B"),
]

CLASSES = ["Negative", "Neutral", "Positive"]


def metrics_path(model: str, condition: str) -> Path:
    if model == "Mistral" and condition == "ENR":
        return MISTRAL_DIR / "Mistral_ENR_BALANCED_test_metrics.json"
    if model != "Mistral":
        return ANOVA_METRICS_DIR / f"{model}_{condition}_seed42_test_metrics_v2.json"
    return MISTRAL_DIR / f"{model}_{condition}_test_metrics.json"


def load_cm(model: str, condition: str) -> np.ndarray:
    with metrics_path(model, condition).open() as fh:
        payload = json.load(fh)
    return np.array(payload["confusion_matrix"], dtype=float)


def row_normalize(cm: np.ndarray) -> np.ndarray:
    row_sum = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, row_sum, out=np.zeros_like(cm), where=row_sum != 0)


def main() -> None:
    deltas = {}
    for model, _ in MODELS:
        bsl = row_normalize(load_cm(model, "BSL"))
        enr = row_normalize(load_cm(model, "ENR"))
        deltas[model] = (enr - bsl) * 100

    vmax = max(float(np.abs(delta).max()) for delta in deltas.values())
    vmax = max(10.0, np.ceil(vmax / 2.5) * 2.5)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 12,
            "axes.titlesize": 18,
            "axes.labelsize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
        }
    )

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=220)
    axes_flat = axes.ravel()

    image = None
    for ax, (model, display) in zip(axes_flat[:5], MODELS):
        delta = deltas[model]
        image = ax.imshow(delta, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_title(display, fontweight="bold", pad=10)
        ax.set_xticks(range(3), CLASSES, rotation=35, ha="right")
        ax.set_yticks(range(3), CLASSES)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")

        for i in range(3):
            for j in range(3):
                value = delta[i, j]
                color = "white" if abs(value) > vmax * 0.55 else "#222222"
                ax.text(
                    j,
                    i,
                    f"{value:+.1f}",
                    ha="center",
                    va="center",
                    color=color,
                    fontweight="bold",
                    fontsize=11,
                )

        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="minor", bottom=False, left=False)

    cax = axes_flat[5]
    cax.axis("off")
    cb = fig.colorbar(image, ax=axes_flat[:5], fraction=0.032, pad=0.075)
    cb.ax.tick_params(labelsize=11)

    fig.subplots_adjust(left=0.07, right=0.84, top=0.95, bottom=0.16, wspace=0.42, hspace=0.62)
    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(OUT)


if __name__ == "__main__":
    main()
