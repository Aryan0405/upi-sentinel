# Evaluation (final)

April (validation split) was used for early stopping, model selection, thresholds and calibration.

Rupee-weighted recall = flagged fraud amount / total fraud amount, all statuses.

Thresholds on raw scores: BLOCK above 0.955512, REVIEW above 0.535101. False alarm rate = flagged genuine rows / all genuine rows (BLOCK+REVIEW).

## PR-AUC

| Label | PR-AUC | 95% CI |
|---|---|---|
| is_fraud | 0.7261 | [0.6841, 0.7690] |
| true_is_fraud | 0.8690 | [0.8356, 0.8956] |

Rules baseline PR-AUC: is_fraud=0.1160, true_is_fraud=0.1346

## is_fraud: tier metrics

| Tier | Flagged | Precision | Recall | Rupee-weighted recall | Flagged share | 95% CI (precision) | 95% CI (recall) | 95% CI (rupee recall) |
|---|---|---|---|---|---|---|---|---|
| BLOCK | 233 | 0.9013 | 0.3565 | 0.4688 | 0.0067 | [0.8640,0.9409] | [0.2974,0.4139] | [0.3748,0.5545] |
| REVIEW | 587 | 0.4378 | 0.4363 | 0.4328 | 0.0168 | [0.3936,0.4831] | [0.3888,0.4871] | [0.3466,0.5308] |
| BLOCK+REVIEW | 820 | 0.5695 | 0.7929 | 0.9016 | 0.0235 | [0.5310,0.6096] | [0.7571,0.8274] | [0.8620,0.9353] |

## true_is_fraud: tier metrics

| Tier | Flagged | Precision | Recall | Rupee-weighted recall | Flagged share | 95% CI (precision) | 95% CI (recall) | 95% CI (rupee recall) |
|---|---|---|---|---|---|---|---|---|
| BLOCK | 233 | 0.9957 | 0.3422 | 0.4640 | 0.0067 | [0.9845,1.0000] | [0.2851,0.3993] | [0.3832,0.5423] |
| REVIEW | 587 | 0.5656 | 0.4897 | 0.4596 | 0.0168 | [0.5222,0.6163] | [0.4451,0.5416] | [0.3835,0.5395] |
| BLOCK+REVIEW | 820 | 0.6878 | 0.8319 | 0.9236 | 0.0235 | [0.6499,0.7250] | [0.7989,0.8629] | [0.8931,0.9467] |

## Tier by label count (ALLOW, REVIEW, BLOCK)

| Label | Label value | ALLOW | REVIEW | BLOCK |
|---|---|---|---|---|
| is_fraud | 0 | 33902 | 330 | 23 |
| is_fraud | 1 | 122 | 257 | 210 |
| true_is_fraud | 0 | 33910 | 255 | 1 |
| true_is_fraud | 1 | 114 | 332 | 232 |

## Recall by fraud type (true_is_fraud only)

| Fraud type | Fraud count | Caught | Recall |
|---|---|---|---|
| account_takeover | 175 | 169 | 0.9657 |
| fake_merchant | 68 | 60 | 0.8824 |
| mule_forwarding | 160 | 143 | 0.8938 |
| qr_scam | 94 | 54 | 0.5745 |
| remote_access | 87 | 72 | 0.8276 |
| social_engineering | 94 | 66 | 0.7021 |

## Results per month

| Month | Label | Rows | Fraud count | PR-AUC | Precision (B+R) | Recall (B+R) | Flagged share (B+R) |
|---|---|---|---|---|---|---|---|
| 2026-05 | is_fraud | 17624 | 307 | 0.7423 | 0.5835 | 0.7622 | 0.0228 |
| 2026-05 | true_is_fraud | 17624 | 352 | 0.8604 | 0.7057 | 0.8040 | 0.0228 |
| 2026-06 | is_fraud | 17220 | 282 | 0.7199 | 0.5561 | 0.8262 | 0.0243 |
| 2026-06 | true_is_fraud | 17220 | 326 | 0.8801 | 0.6706 | 0.8620 | 0.0243 |

## False alarm rate by age group

### is_fraud

| Age group | Rows | Genuine rows | False alarms | False alarm rate |
|---|---|---|---|---|
| 18-25 | 9712 | 9529 | 102 | 0.0107 |
| 26-35 | 11361 | 11166 | 126 | 0.0113 |
| 36-45 | 6912 | 6820 | 67 | 0.0098 |
| 46-60 | 4784 | 4708 | 41 | 0.0087 |
| 60+ | 2075 | 2032 | 17 | 0.0084 |

### true_is_fraud

| Age group | Rows | Genuine rows | False alarms | False alarm rate |
|---|---|---|---|---|
| 18-25 | 9712 | 9504 | 76 | 0.0080 |
| 26-35 | 11361 | 11118 | 78 | 0.0070 |
| 36-45 | 6912 | 6812 | 58 | 0.0085 |
| 46-60 | 4784 | 4701 | 31 | 0.0066 |
| 60+ | 2075 | 2031 | 13 | 0.0064 |

## False alarm rate by transaction city

### is_fraud

| City | Rows | Genuine rows | False alarms | False alarm rate |
|---|---|---|---|---|
| Ahmedabad | 2125 | 2080 | 25 | 0.0120 |
| Bengaluru | 4119 | 4046 | 41 | 0.0101 |
| Chennai | 2718 | 2688 | 23 | 0.0086 |
| Delhi | 5286 | 5168 | 49 | 0.0095 |
| Hyderabad | 3055 | 3012 | 29 | 0.0096 |
| Indore | 1596 | 1578 | 18 | 0.0114 |
| Jaipur | 1779 | 1749 | 27 | 0.0154 |
| Kolkata | 2415 | 2380 | 20 | 0.0084 |
| Lucknow | 1523 | 1507 | 8 | 0.0053 |
| Mumbai | 5487 | 5391 | 50 | 0.0093 |
| Patna | 1799 | 1764 | 21 | 0.0119 |
| Pune | 2942 | 2892 | 42 | 0.0145 |

### true_is_fraud

| City | Rows | Genuine rows | False alarms | False alarm rate |
|---|---|---|---|---|
| Ahmedabad | 2125 | 2071 | 16 | 0.0077 |
| Bengaluru | 4119 | 4037 | 30 | 0.0074 |
| Chennai | 2718 | 2685 | 18 | 0.0067 |
| Delhi | 5286 | 5153 | 35 | 0.0068 |
| Hyderabad | 3055 | 3002 | 19 | 0.0063 |
| Indore | 1596 | 1573 | 14 | 0.0089 |
| Jaipur | 1779 | 1741 | 19 | 0.0109 |
| Kolkata | 2415 | 2375 | 17 | 0.0072 |
| Lucknow | 1523 | 1508 | 8 | 0.0053 |
| Mumbai | 5487 | 5380 | 35 | 0.0065 |
| Patna | 1799 | 1759 | 13 | 0.0074 |
| Pune | 2942 | 2882 | 32 | 0.0111 |
