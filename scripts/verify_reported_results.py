#!/usr/bin/env python3
"""Verify the primary metrics reported in the manuscript."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


EXPECTED_FIXED = {
    ("LR", "BSL"): (0.5773, 0.6316),
    ("LR", "ENR"): (0.6011, 0.6533),
    ("RF", "BSL"): (0.5865, 0.6440),
    ("RF", "ENR"): (0.5110, 0.5851),
    ("XGB", "BSL"): (0.5343, 0.6254),
    ("XGB", "ENR"): (0.5763, 0.6594),
    ("CNN1D", "BSL"): (0.5311, 0.6254),
    ("CNN1D", "ENR"): (0.5277, 0.6223),
}

EXPECTED_MISTRAL = {
    "Mistral_BSL_test_metrics.json": (0.4893, 0.5480),
    "Mistral_ENR_test_metrics.json": (0.4436, 0.5449),
    "Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_test_metrics.json": (0.4891, 0.5263),
    "Mistral_ENR_BALANCED_test_metrics.json": (0.5172, 0.5604),
}


def rounded_pair(values: tuple[float, float]) -> tuple[float, float]:
    return tuple(round(v, 4) for v in values)


def verify_fixed_run() -> None:
    path = ROOT / "results/anova_revalidation/metrics/multiseed_raw_v2.csv"
    rows = list(csv.DictReader(path.open()))
    seed42 = {(r["model"], r["condition"]): r for r in rows if r["seed"] == "42"}
    for key, expected in EXPECTED_FIXED.items():
        row = seed42[key]
        observed = rounded_pair((float(row["macro_f1"]), float(row["accuracy"])))
        if observed != expected:
            raise AssertionError(f"{key}: expected {expected}, observed {observed}")


def verify_mistral() -> None:
    base = ROOT / "results/mistral"
    for filename, expected in EXPECTED_MISTRAL.items():
        data = json.loads((base / filename).read_text())
        observed = rounded_pair((float(data["macro_f1"]), float(data["accuracy"])))
        if observed != expected:
            raise AssertionError(f"{filename}: expected {expected}, observed {observed}")

    balanced = json.loads((base / "Mistral_ENR_BALANCED_test_metrics.json").read_text())
    counts = balanced["has_nonzero_enr_features_counts"]
    if counts != {"False": 299, "True": 24}:
        raise AssertionError(f"Unexpected Mistral balanced cue counts: {counts}")


def verify_split() -> None:
    split = json.loads((ROOT / "data/gold/GEN_split_gld_reddit_ids_v02.json").read_text())
    sizes = split.get("sizes") or split.get("split_sizes")
    if sizes != {"train": 968, "val": 323, "test": 323}:
        raise AssertionError(f"Unexpected split sizes: {sizes}")


def main() -> None:
    verify_fixed_run()
    verify_mistral()
    verify_split()
    print("All primary reported metrics verified.")


if __name__ == "__main__":
    main()
