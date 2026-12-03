# Anomaly detection

Isolation Forest (300 trees) fit on the train split without labels, using the logistic preprocessing from `src/train.py`. Validation split only (2026-04-01 <= timestamp < 2026-05-01); the test split is not scored and `ground_truth.csv` is not loaded.

## PR-AUC on validation (`is_fraud`)

| Variant | Validation PR-AUC |
|---|---|
| Supervised alone (lightgbm) | 0.7482 |
| Anomaly score alone | 0.3459 |
| Supervised + anomaly score as feature | 0.7392 |

## Alert lists at 2% total budget

Total budget = 330 rows. The union takes the top 165 rows from each list, then fills the remaining slots by alternating the next-highest supervised and anomaly rows (skipping duplicates) until it reaches exactly 330.

| List | Flagged | Precision | Recall |
|---|---|---|---|
| Supervised alone at 2% | 330 | 0.6000 | 0.7765 |
| Union of supervised + anomaly (half each) | 330 | 0.5182 | 0.6706 |

## Decision: no measurable gain

The anomaly score is not kept: PR-AUC moved from 0.7482 to 0.7392 (change -0.0090, not more than 0.01), so there is no measurable gain. The chosen model is left unchanged.
