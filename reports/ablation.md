# Ablation

LightGBM with cumulative feature groups, same train/validation split and PR-AUC against `is_fraud`.

| Feature groups | # features | Validation PR-AUC | Best iteration |
|---|---|---|---|
| request | 7 | 0.2296 | 132 |
| request+payer_history | 15 | 0.4347 | 381 |
| request+payer_history+novelty | 19 | 0.4897 | 152 |
| request+payer_history+novelty+receiver | 26 | 0.7283 | 313 |
| request+payer_history+novelty+receiver+flow | 29 | 0.7482 | 290 |
| request+payer_history+novelty+receiver+flow+profile | 32 | 0.7482 | 373 |
