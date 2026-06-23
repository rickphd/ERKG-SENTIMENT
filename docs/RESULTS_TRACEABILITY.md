# Results Traceability

This document maps the main manuscript results to the repository files from which they can be inspected or recomputed.

## Overall Model Comparison

Manuscript result: overall test performance by model family and condition.

| Model family | Condition | Source file | Notes |
|---|---|---|---|
| LR, RF, XGB, CNN1D | BSL and ENR | `results/anova_revalidation/metrics/multiseed_raw_v2.csv` | Fixed-run values use seed `42`. |
| Mistral-7B | BSL | `results/mistral/Mistral_BSL_test_metrics.json` | Fixed-seed QLoRA run. |
| Mistral-7B | ENR | `results/mistral/Mistral_ENR_BALANCED_test_metrics.json` | Balanced selective ENR interface. |

## ML/CNN1D Three-Seed Summary

Manuscript result: three-seed summary for the explicit-feature ENR interface.

```text
results/anova_revalidation/metrics/multiseed_summary_v2.csv
```

The three seeds are `42`, `123`, and `2024`. Mistral-7B is reported separately because the QLoRA experiments are fixed-seed runs.

## Per-Class F1 And Error Redistribution

Manuscript results: per-class F1 table and row-normalized confusion-matrix delta figure.

```text
results/anova_revalidation/predictions/
results/mistral/*_test_predictions.csv
```

For Mistral-7B, the ENR condition in the main comparison corresponds to `Mistral_ENR_BALANCED_test_predictions.csv`.

## Mistral-7B Prompt Interfaces

Manuscript result: prompt-interface sensitivity analysis.

| Interface | Metric file |
|---|---|
| BSL | `results/mistral/Mistral_BSL_test_metrics.json` |
| Canonical ENR | `results/mistral/Mistral_ENR_test_metrics.json` |
| Selective canonical-signals ENR | `results/mistral/Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_test_metrics.json` |
| Balanced selective ENR | `results/mistral/Mistral_ENR_BALANCED_test_metrics.json` |

The balanced selective ENR file records the number of test instances with at least one active ontology cue:

```json
"has_nonzero_enr_features_counts": {
  "False": 299,
  "True": 24
}
```

This corresponds to 24 of 323 test instances with active ontology cues.

## Feature Selection

Manuscript result: train-only ANOVA ontology-feature selection for LR, RF, XGB, and CNN1D.

```text
results/feature_selection/ENR_selected_ont_features_anova_train_only.json
```

The selected variables define the explicit ENR side-feature block for the non-LLM models.

## RF Ontology-Feature Importance

Manuscript result: ontology-derived feature-importance figure for the Random Forest ENR model.

```text
results/interpretability/rf_enr_ontology_importance_contrast.csv
results/interpretability/rf_enr_ontology_importance_contrast_summary.json
```

The summary file reports:

```json
"top4_cumulative_share_of_ontology_importance": 0.8697636384254928
```

After percentage conversion and rounding, this is 86.98%.

## Split And Support

The split file is:

```text
data/gold/GEN_split_gld_reddit_ids_v02.json
```

Support checks are recorded in:

```text
results/feature_selection/support_verification.json
```

Expected test support:

| Class | Support |
|---|---:|
| Negative | 48 |
| Neutral | 119 |
| Positive | 156 |
| Total | 323 |
