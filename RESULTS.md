# Three-epoch pilot results

This educational pilot classifies **eye annotations**, not diagnoses. It uses an internal holdout disjoint by recorded patient ID, not an external hospital or the official challenge test. The original notebook already explored this mirror; a new split does not establish independent external evidence.

## Run and cohort

The run used the [Kaggle ODIR-5K mirror, version 2](https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k): 6,392 matched and readable files from 3,358 recorded IDs before label filtering. The mirror images measure 512 × 512 pixels and were resized to 128 × 128 for the frozen MobileNetV2 model. The pipeline included 6,037 eyes and excluded 173 quality-flagged, 41 uncertain, and 141 unmapped or ambiguous annotations. No exact decoded RGB duplicates were found. Near duplicates or patients with multiple IDs cannot be ruled out.

| Partition | NORMAL | ANNOTATED_ABNORMAL | Eyes | Recorded IDs |
|---|---:|---:|---:|---:|
| Train | 1,972 | 2,253 | 4,225 | 2,284 |
| Validation | 423 | 481 | 904 | 490 |
| Internal test | 423 | 485 | 908 | 490 |

Exact pilot command (see [README](README.md) for dependencies and data access):

```bash
python run.py --csv /path/to/full_df.csv --images /path/to/preprocessed_images --output ./pilot-results --epochs 3 --threads 7
```

Checkpoint: epoch 3 of 3, chosen by validation ROC-AUC. The decision threshold of **0.58** was selected on validation scores only, by highest balanced accuracy among candidates from 0.20 to 0.80 in 0.02 increments, with ties broken by closeness to 0.50 then the higher threshold. The threshold is descriptive, not a medical operating point.

## Confusion matrix and metrics

`ANNOTATED_ABNORMAL` is the positive class. Rows are source annotations and columns are predicted labels. On the internal test split:

| Actual ↓ / predicted → | NORMAL | ANNOTATED_ABNORMAL |
|---|---:|---:|
| NORMAL | 358 | 65 |
| ANNOTATED_ABNORMAL | 248 | 237 |

The model matched 237 abnormal annotations and missed 248 at the selected threshold. It matched 358 normal annotations and flagged 65 normal-labelled eyes as abnormal.

| Partition | Sensitivity | Specificity | Balanced accuracy | Precision | Accuracy | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Validation | 50.5% | 84.4% | 67.5% | 78.6% | 66.4% | 0.725 | 0.782 |
| Internal test | 48.9% | 84.6% | 66.7% | 78.5% | 65.5% | 0.741 | 0.791 |

The denominators are eyes, not patients. Results cannot be compared directly to the original notebook, which used different labels, splits and preprocessing. The [machine-readable summary](pilot-metrics.json) includes aggregates only; images, weights, credentials, patient IDs and row-level predictions are not included.
