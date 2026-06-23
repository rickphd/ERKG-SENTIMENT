# Repository Inventory

This document describes the repository contents and the role of each file group in reproducing or verifying the paper results.

## Figures

| Path | Description |
|---|---|
| `figures/` | Figure files generated from stored results and used for result inspection. |

## Data

| Path | Description |
|---|---|
| `data/gold/gold_enriched_ontology.parquet` | Gold benchmark with text fields, labels, and ontology-derived variables. |
| `data/gold/GEN_split_gld_reddit_ids_v02.json` | ID-based train/validation/test split used in the experiments. |
| `data/gold/gold_enriched_ontology_metadata.json` | Metadata for the Gold benchmark. |
| `data/gold/rdf/ontology/` | RDF, SKOS, SHACL, and rule resources used by the ontology layer. |
| `data/labels/BSL_gold_labels_manual_v02.parquet` | Label file used to construct the Gold benchmark. |

## Results

| Path | Description |
|---|---|
| `results/anova_revalidation/metrics/` | Metric files for LR, RF, XGB, and CNN1D under BSL and ENR. |
| `results/anova_revalidation/predictions/` | Test-set predictions for LR, RF, XGB, and CNN1D. |
| `results/mistral/` | Mistral-7B prompt-interface metrics, predictions, and prompt definitions. |
| `results/feature_selection/` | Train-only ANOVA ontology-feature selection and support verification. |
| `results/interpretability/` | Random Forest ontology-feature importance outputs. |

## Code

| Path | Description |
|---|---|
| `src/` | Core ingestion, enrichment, ontology, evaluation, and training utilities. |
| `scripts/experiments/` | Scripts for feature selection, model training, and result validation. |
| `scripts/figures/` | Scripts for regenerating figures from stored results. |
| `scripts/verify_reported_results.py` | Consistency checks for primary reported metrics and split support. |

## Runtime Outputs

Training scripts write model binaries, adapter checkpoints, and temporary
caches during execution. Reported predictions, metrics, split definitions,
ontology resources, and figures are stored in the paths listed above.
