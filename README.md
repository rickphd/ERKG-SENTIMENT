# ERKG-SENTIMENT

Repository for the paper:

**Ontology-Enhanced Medallion Architecture for Multilingual Sentiment Analysis on Reddit**

This repository provides the data files, ontology resources, source code,
experiment outputs, prompt definitions, and figures needed to inspect and
reproduce the results reported in the paper.

Repository URL: <https://github.com/rickphd/ERKG-SENTIMENT>

## Repository Layout

```text
data/
  gold/                         Gold benchmark, split file, and RDF/SHACL ontology resources
  labels/                       Label file used to construct the Gold benchmark
figures/                        Figures generated from stored results
results/
  anova_revalidation/           ML and CNN1D metrics and predictions
  mistral/                      Mistral-7B prompt-interface metrics, predictions, and prompts
  feature_selection/            Train-only ANOVA ontology-feature selection
  interpretability/             Random Forest ontology-feature importance analysis
scripts/
  experiments/                  Training, validation, and feature-selection scripts
  figures/                      Figure-generation scripts
src/                            Pipeline source code
docs/                           Result traceability and repository inventory
```

## Result Sources

The main reported values are traceable to the following files:

| Reported item | Source file or directory |
|---|---|
| ML/CNN1D fixed-run metrics, seed 42 | `results/anova_revalidation/metrics/multiseed_raw_v2.csv` |
| ML/CNN1D three-seed summary | `results/anova_revalidation/metrics/multiseed_summary_v2.csv` |
| Mistral-7B BSL metrics | `results/mistral/Mistral_BSL_test_metrics.json` |
| Mistral-7B canonical ENR metrics | `results/mistral/Mistral_ENR_test_metrics.json` |
| Mistral-7B selective canonical-signals metrics | `results/mistral/Mistral_ENR_SELECTIVE_CANONICAL_SIGNALS_test_metrics.json` |
| Mistral-7B balanced selective ENR metrics | `results/mistral/Mistral_ENR_BALANCED_test_metrics.json` |
| Train-only ANOVA ontology-feature selection | `results/feature_selection/ENR_selected_ont_features_anova_train_only.json` |
| RF ontology-feature importance | `results/interpretability/rf_enr_ontology_importance_contrast.csv` |

See `docs/RESULTS_TRACEABILITY.md` for the table-by-table and figure-by-figure mapping between manuscript results and repository files.

## Data And Split

The Gold benchmark used in the experiments is stored at:

```text
data/gold/gold_enriched_ontology.parquet
```

The train/validation/test partition is defined by ID in:

```text
data/gold/GEN_split_gld_reddit_ids_v02.json
```

The expected test-set support is:

| Class | Support |
|---|---:|
| Negative | 48 |
| Neutral | 119 |
| Positive | 156 |
| Total | 323 |

All reported test metrics should be computed with this split.

## Verification

Install the Python dependencies listed in `requirements.txt`, then run:

```bash
python scripts/verify_reported_results.py
```

The verification script checks the primary reported metrics, the split support, and the Mistral-7B balanced selective ENR cue counts.

## Computational Requirements

The stored metrics and predictions are sufficient to verify the reported test-set results. Re-running the classical ML and CNN1D experiments requires the packages listed in `requirements.txt`. Re-running the Mistral-7B QLoRA experiments requires a CUDA-capable GPU environment and the additional packages listed in `scripts/experiments/requirements_mistral.txt`.

Training scripts write model weights and adapter checkpoints to their configured output directories. The reported predictions and metrics are stored under `results/`.
