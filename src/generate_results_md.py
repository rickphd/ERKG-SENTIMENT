#!/usr/bin/env python
"""Genera/actualiza la tabla de resultados en README.md.
Lee métricas baseline y enriquecidas desde artifacts y reemplaza el bloque
entre <!-- RESULTS_TABLE_START --> y <!-- RESULTS_TABLE_END -->.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
README = ROOT / "README.md"
BASELINE_METRIC = ROOT / "artifacts" / "BSL" / "metrics" / "BSL_metric_gld_performance_v01.json"
ENRICHED_METRIC = ROOT / "artifacts" / "ENR" / "metrics" / "ENR_metric_gld_performance_v01.json"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def format_metric_row(name: str, data: dict) -> str:
    if not data:
        return f"| {name} | N/A | N/A | N/A | N/A |"
    # Intenta tanto claves de nivel superior como anidadas (validación/prueba)
    # Prefiere prueba si está presente, de lo contrario nivel superior, de lo contrario validación
    if "test" in data:
        m = data["test"]
    elif "validation" in data:
        m = data["validation"]
    else:
        m = data
    acc = m.get("accuracy", "-")
    f1_macro = m.get("f1_macro", m.get("f1_macro_score", "-"))
    prec_macro = m.get("precision_macro", m.get("precision", "-"))
    f1_weighted = m.get("f1_weighted", "-")
    return (
        f"| {name} | {acc:.3f} | {f1_macro:.3f} | "
        f"{prec_macro if isinstance(prec_macro, (int, float)) else prec_macro} | "
        f"{f1_weighted if isinstance(f1_weighted, (int, float)) else f1_weighted} |"
    )


def build_table(bsl: dict, enr: dict) -> str:
    header = (
        "| Modelo | Accuracy | F1 Macro | Precision Macro | F1 Weighted |\n"
        "|--------|----------|----------|-----------------|-------------|"
    )
    rows = [
        format_metric_row("Baseline (TF-IDF + LR)", bsl),
        format_metric_row("Enriched (TF-IDF + Ontology)", enr),
    ]
    return "\n".join([header] + rows)


def replace_block(readme_text: str, new_block: str) -> str:
    pattern = r"<!-- RESULTS_TABLE_START -->(.*?)<!-- RESULTS_TABLE_END -->"

    return re.sub(
        pattern,
        f"<!-- RESULTS_TABLE_START -->\n{new_block}\n<!-- RESULTS_TABLE_END -->",
        readme_text,
        flags=re.DOTALL,
    )


def main() -> None:
    bsl = load_json(BASELINE_METRIC)
    enr = load_json(ENRICHED_METRIC)
    table = build_table(bsl, enr)
    original = README.read_text(encoding="utf-8")
    updated = replace_block(original, table)
    README.write_text(updated, encoding="utf-8")
    print("Tabla de resultados actualizada en README.md")
    print(table)


if __name__ == "__main__":
    main()
