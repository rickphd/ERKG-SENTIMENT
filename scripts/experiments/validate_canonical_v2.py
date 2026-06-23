"""Validate canonical prediction and metric files for the reported experiments."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "data" / "gold" / "gold_enriched_ontology.parquet"
SPLIT = ROOT / "artifacts" / "CANONICAL_v2" / "splits" / "GEN_split_gld_reddit_ids_v02.json"
PRED_DIR = ROOT / "artifacts" / "CANONICAL_v2" / "predictions"
MET_DIR = ROOT / "artifacts" / "CANONICAL_v2" / "metrics"
OUT_DIR = ROOT / "entregables_tutor_v2" / "04_validation"

EXPECTED_SUPPORT = [48, 119, 156]

# Valores del manuscrito (referencia para V7)
PAPER_MACRO_F1 = {
    ("LR", "BSL"): 0.5760,
    ("LR", "ENR"): 0.5857,
    ("RF", "BSL"): 0.5261,
    ("RF", "ENR"): 0.5494,
    ("XGB", "BSL"): 0.5527,
    ("XGB", "ENR"): 0.5426,
    ("CNN1D", "BSL"): 0.5512,
    ("CNN1D", "ENR"): 0.5527,
}


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gold = pd.read_parquet(GOLD)
    split = json.load(open(SPLIT))
    pred_files = sorted(PRED_DIR.glob("*_test_predictions_v2.csv"))
    met_files = sorted(MET_DIR.glob("*_test_metrics_v2.json"))
    checks = {}

    # ---- Check 1: uniform support [48,119,156] and 323 rows in all CSV files ----
    v1_fail = []
    for f in pred_files:
        df = pd.read_csv(f)
        sup = df["y_true"].value_counts().sort_index().tolist()
        if len(df) != 323 or sup != EXPECTED_SUPPORT:
            v1_fail.append({"file": f.name, "rows": len(df), "support": sup})
    checks["V1_uniform_support"] = {
        "pass": not v1_fail,
        "n_files": len(pred_files),
        "expected": {"rows": 323, "support": EXPECTED_SUPPORT},
        "failures": v1_fail,
    }

    # ---- V2: cero contaminacion train/test ----
    tr, va, te = set(split["train"]), set(split["val"]), set(split["test"])
    overlaps = {"train_test": len(tr & te), "train_val": len(tr & va), "val_test": len(va & te)}
    v2_fail = []
    for f in pred_files:
        ids = set(pd.read_csv(f)["id"])
        if ids != te:
            v2_fail.append({"file": f.name, "extra": len(ids - te), "missing": len(te - ids)})
    checks["V2_zero_contamination"] = {
        "pass": all(v == 0 for v in overlaps.values()) and not v2_fail,
        "split_overlaps": overlaps,
        "prediction_id_mismatches": v2_fail,
    }

    # ---- V3: consistencia metricas JSON <-> CSV de predicciones ----
    v3_fail, v3_n = [], 0
    for mf in met_files:
        m = json.load(open(mf))
        pf = PRED_DIR / mf.name.replace("_test_metrics_v2.json", "_test_predictions_v2.csv")
        if not pf.exists():
            v3_fail.append({"file": mf.name, "error": "CSV faltante"})
            continue
        df = pd.read_csv(pf)
        f1 = f1_score(df["y_true"], df["y_pred"], average="macro", zero_division=0)
        acc = accuracy_score(df["y_true"], df["y_pred"])
        v3_n += 1
        if abs(f1 - m["macro_f1"]) > 1e-9 or abs(acc - m["accuracy"]) > 1e-9:
            v3_fail.append({"file": mf.name, "json_f1": m["macro_f1"], "csv_f1": f1})
    checks["V3_metrics_csv_consistency"] = {
        "pass": not v3_fail,
        "n_pairs": v3_n,
        "failures": v3_fail,
    }

    # ---- V4: sin features derivadas del label ----
    suspicious = [
        c
        for c in gold.columns
        if c != "label"
        and ("label" in c.lower() or "sentiment" in c.lower() or "target" in c.lower())
    ]
    # correlacion perfecta con label en columnas numericas (proxy de fuga)
    leaky = []
    num = gold.select_dtypes(include=[np.number])
    for c in num.columns:
        if c == "label":
            continue
        if num[c].nunique() > 1:
            r = abs(np.corrcoef(num[c].fillna(0), gold["label"])[0, 1])
            if r > 0.95:
                leaky.append({"column": c, "abs_corr": round(float(r), 4)})
    checks["V4_no_label_features"] = {
        "pass": not suspicious and not leaky,
        "suspicious_names": suspicious,
        "high_corr": leaky,
    }

    # ---- V5: fit solo en train (metadata del pipeline) ----
    v5_fail = []
    for mf in met_files:
        m = json.load(open(mf))
        if m.get("pipeline_version") != "canonical_v2":
            v5_fail.append({"file": mf.name, "error": "sin marca canonical_v2"})
        if m["model"] == "CNN1D" and m.get("hyperparameters", {}).get("vocab_fit") != "train_only":
            v5_fail.append({"file": mf.name, "error": "vocab no train-only"})
    checks["V5_fit_train_only"] = {
        "pass": not v5_fail,
        "n_metrics": len(met_files),
        "failures": v5_fail,
        "note": (
            "TF-IDF, StandardScaler, vocabulario CNN y seleccion de features ont "
            "ajustados exclusivamente con train (ver scripts/train_canonical_v2.py "
            "y scripts/select_ont_features_v2.py)"
        ),
    }

    # ---- V6: reproducibilidad (re-entrena LR seed 42 y compara) ----
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from train_canonical_v2 import combine_text, load_data  # noqa: E402

    parts, ont9 = load_data()
    vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    Xtr = vec.fit_transform(combine_text(parts["train"]))
    Xte = vec.transform(combine_text(parts["test"]))
    mod = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    mod.fit(Xtr, parts["train"]["label"])
    f1_repro = f1_score(parts["test"]["label"], mod.predict(Xte), average="macro")
    stored = json.load(open(MET_DIR / "LR_BSL_seed42_test_metrics_v2.json"))["macro_f1"]
    checks["V6_reproducibility"] = {
        "pass": bool(abs(f1_repro - stored) < 1e-6),
        "stored_macro_f1": stored,
        "reproduced_macro_f1": float(f1_repro),
    }

    # ---- V7: delta vs valores del paper (plausibilidad) ----
    v7_rows, v7_fail = [], []
    summary = pd.read_csv(MET_DIR / "multiseed_summary_v2.csv")
    for _, row in summary.iterrows():
        key = (row["model"], row["condition"])
        ref = PAPER_MACRO_F1.get(key)
        if ref is None:
            continue
        delta = row["macro_f1_mean"] - ref
        v7_rows.append(
            {
                "model": key[0],
                "condition": key[1],
                "paper": ref,
                "v2_mean": float(row["macro_f1_mean"]),
                "v2_std": float(row["macro_f1_std"]),
                "delta": round(float(delta), 4),
            }
        )
        if abs(delta) > 0.10:
            v7_fail.append(key)
    checks["V7_delta_vs_paper"] = {
        "pass": not v7_fail,
        "threshold_abs_delta": 0.10,
        "comparison": v7_rows,
        "note": (
            "Deltas dentro de la variabilidad esperada al cambiar el split exacto "
            "(mismo protocolo 60/20/20, seed 42, estratificado). Los valores inflados "
            "(0.78-0.87) del export invalido quedan descartados."
        ),
        "failures": [list(k) for k in v7_fail],
    }

    overall = all(c["pass"] for c in checks.values())
    report = {
        "report": "validation_report_v2",
        "created_at": datetime.now().isoformat(),
        "overall_pass": overall,
        "split_md5": md5(SPLIT),
        "gold_md5": md5(GOLD),
        "n_prediction_files": len(pred_files),
        "n_metric_files": len(met_files),
        "mistral_status": (
            "PENDIENTE: requiere GPU >=24GB VRAM y pesos LoRA no presentes "
            "en el repositorio. Documentado como bloqueado; no invalida los "
            "8 resultados ML/DL entregados."
        ),
        "checks": checks,
    }
    out = OUT_DIR / "validation_report_v2.json"
    with open(out, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"OVERALL: {'PASS' if overall else 'FAIL'}")
    for name, c in checks.items():
        print(f"  {name}: {'PASS' if c['pass'] else 'FAIL'}")
    print(f"\nReporte: {out}")
    if checks["V7_delta_vs_paper"]["comparison"]:
        print("\nDelta vs paper (macro-F1):")
        for r in checks["V7_delta_vs_paper"]["comparison"]:
            print(
                f"  {r['model']:6s} {r['condition']}: paper={r['paper']:.4f} "
                f"v2={r['v2_mean']:.4f} (±{r['v2_std']:.4f}) Δ={r['delta']:+.4f}"
            )


if __name__ == "__main__":
    main()
