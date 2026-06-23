# Gold Label File

This directory contains the label file used to construct the Gold benchmark for the experiments.

```text
BSL_gold_labels_manual_v02.parquet
```

The benchmark uses three sentiment classes:

| Class | Label id |
|---|---:|
| Negative | 0 |
| Neutral | 1 |
| Positive | 2 |

The ID-based train/validation/test split is stored at:

```text
data/gold/GEN_split_gld_reddit_ids_v02.json
```

Use this split when reproducing the paper results.
