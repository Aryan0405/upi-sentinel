# Model comparison

Trained on the train split (timestamp < 2026-04-01), scored on the validation split (2026-04-01 <= timestamp < 2026-05-01) with PR-AUC against `is_fraud`.

| Model | Validation PR-AUC |
|---|---|
| lightgbm | 0.7482 |
| random_forest | 0.7123 |
| logistic | 0.6271 |
| rules | 0.1702 |

Selected model: **lightgbm** (validation PR-AUC 0.7482; best overall 0.7482; a simpler model within 0.01 is preferred).
