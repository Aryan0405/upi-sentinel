# UPI Sentinel: synthetic UPI transaction data

**Fully synthetic.** All IDs, people and merchants are fictional. Period: 1 Jan 2026 to 30 Jun 2026. Seed: 42.
Regenerate with `python generate_data.py` (needs numpy and pandas).

## Files
| File | Rows | Use |
|---|---|---|
| data/transactions.csv | 100,000 | Event log. `is_fraud` is the observed (noisy) label |
| data/users.csv | 3,000 | Payer profile |
| data/payees.csv | 9,210 | Receiver profile (people and merchants) |
| data/ground_truth.csv | 100,000 | True label, fraud type, episode ID. **Evaluation only, never a feature** |

## transactions.csv
| Column | Meaning |
|---|---|
| txn_id | Unique ID in time order |
| timestamp | Local time (IST) |
| payer_id, payee_id | Join to users.csv and payees.csv. Payee IDs starting with M are merchants |
| txn_type | P2P or P2M |
| initiation_mode | qr_scan, intent, mobile_number, vpa_id, collect (merchant only) |
| amount | INR |
| status, failure_reason | SUCCESS or FAILED; WRONG_PIN, BANK_TIMEOUT, INSUFFICIENT_FUNDS, LIMIT_EXCEEDED |
| payer_bank, psp_app | Bank and UPI app |
| device_id, device_os, network_type | Device context |
| txn_city, latitude, longitude | Location (random jitter around city centre) |
| is_fraud | Observed label |

Other tables: users (payer_id, age_group, home_city, account_open_date); payees (payee_id, payee_type, merchant_category, payee_city, payee_bank, account_open_date).

## Fraud scenarios
account_takeover, social_engineering, qr_scam, remote_access, fake_merchant, mule_forwarding.

## Deliberate difficulty
- Genuine users change phones, travel, pay new people, make large and late-night payments, and send bursts.
- Some genuine users pay accounts that are also mules.
- Part of the true fraud is labelled 0 (unreported) and a few genuine payments are labelled 1 (disputed).

## Limitations (state these in any report)
1. **Fraud is heavily enriched** (about 2% of rows). Real reported UPI fraud is roughly 0.0007% of transactions. Precision here does not transfer to real traffic.
2. **Models recover rules written into the simulator.** Scores say nothing about real-world detection.
3. Scenario mix and mule behaviour are assumptions, not measured frequencies.
4. Labels have no reporting delay. Real labels arrive days or weeks later; simulate this in the pipeline.
5. No account balances, no incoming credits from outside the log, simplified INR 1 lakh daily cap for all payments.
6. Only payers in users.csv have outgoing history; most mules are visible only as receivers.
7. GPS coordinates are noise around a city, so fine-grained travel speed features are meaningless.

## Reference baselines
Train: before 1 May 2026. Test: May and June. Trained on `is_fraud`, scored against ground truth.
Features were built only from earlier transactions plus payee account age.

| Model | PR-AUC (true labels) | PR-AUC (observed labels) |
|---|---|---|
| HistGradientBoosting, raw columns only | 0.28 | 0.23 |
| Logistic regression, engineered | 0.73 | 0.62 |
| Random forest, engineered | 0.81 | 0.69 |
| HistGradientBoosting, engineered | 0.83 | 0.70 |
| Isolation Forest, engineered | 0.36 | 0.32 |

A result far above these is a reason to look for leakage.
