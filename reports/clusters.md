# Receiver clusters

Person payees with at least 3 successful receipts before train_end (2026-04-01); features built only from transactions before train_end. Features standardised before clustering. Ground truth was loaded only after k and settings were chosen. A fraud receiver is a payee with at least one transaction before train_end whose true_is_fraud = 1 (regardless of transaction status), per ground_truth.csv.

## Model selection (silhouette + stability, no ground truth)

K-Means with n_init=10. Stability = mean pairwise adjusted Rand index over 10 seeds.

| k | Silhouette | Stability (mean pairwise ARI) |
|---|---|---|
| 2 (chosen) | 0.7282 | 1.0000 |
| 3 | 0.2042 | 0.9986 |
| 4 | 0.2144 | 0.9821 |
| 5 | 0.2238 | 0.7778 |
| 6 | 0.2243 | 0.7373 |
| 7 | 0.2293 | 0.9468 |
| 8 | 0.2139 | 0.8105 |

Chosen k = 2 (highest silhouette, tie-break on stability). HDBSCAN settings: min_cluster_size=10.

Base share of fraud receivers = 0.0358 (103 of 2874 clustered payees). Total fraud receivers before train_end = 145.

## K-Means (k=2)

| Cluster | Size | Fraud receivers | Share of fraud receivers | Lift over base | Share of all fraud receivers |
|---|---|---|---|---|---|
| 0 | 2815 | 45 | 0.0160 | 0.45 | 0.3103 |
| 1 | 59 | 58 | 0.9831 | 27.43 | 0.4000 |

Note: "Share of all fraud receivers" is computed over all fraud receivers before train_end, including unclustered ones.

## HDBSCAN

| Cluster | Size | Fraud receivers | Share of fraud receivers | Lift over base | Share of all fraud receivers |
|---|---|---|---|---|---|
| noise | 449 | 84 | 0.1871 | 5.22 | 0.5793 |
| 0 | 12 | 0 | 0.0000 | 0.00 | 0.0000 |
| 1 | 469 | 4 | 0.0085 | 0.24 | 0.0276 |
| 2 | 168 | 0 | 0.0000 | 0.00 | 0.0000 |
| 3 | 475 | 0 | 0.0000 | 0.00 | 0.0000 |
| 4 | 173 | 0 | 0.0000 | 0.00 | 0.0000 |
| 5 | 17 | 0 | 0.0000 | 0.00 | 0.0000 |
| 6 | 236 | 1 | 0.0042 | 0.12 | 0.0069 |
| 7 | 11 | 1 | 0.0909 | 2.54 | 0.0069 |
| 8 | 343 | 10 | 0.0292 | 0.81 | 0.0690 |
| 9 | 119 | 3 | 0.0252 | 0.70 | 0.0207 |
| 10 | 76 | 0 | 0.0000 | 0.00 | 0.0000 |
| 11 | 22 | 0 | 0.0000 | 0.00 | 0.0000 |
| 12 | 32 | 0 | 0.0000 | 0.00 | 0.0000 |
| 13 | 144 | 0 | 0.0000 | 0.00 | 0.0000 |
| 14 | 69 | 0 | 0.0000 | 0.00 | 0.0000 |
| 15 | 47 | 0 | 0.0000 | 0.00 | 0.0000 |
| 16 | 12 | 0 | 0.0000 | 0.00 | 0.0000 |

Note: "Share of all fraud receivers" is computed over all fraud receivers before train_end, including unclustered ones.

## Verdict

Useful: stability 1.0000 >= 0.8 and a cluster has lift 27.43 >= 3x the base share of fraud receivers.

## Cluster profile (medians)

| Cluster | receipts | unique_payers | new_payer_share | median_amount | peak_24h | account_age_days | follow_share | Payees with outgoing history |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.00 | 3.00 | 0.67 | 680.00 | 1.00 | 1561.00 | 0.00 | 1000 |
| 1 | 12.00 | 8.00 | 0.60 | 4296.50 | 3.00 | 203.00 | 0.50 | 35 |

## Baseline: top payees by peak_24h

Small K-Means cluster is cluster 1 with 59 payees. Taking the top 59 payees by peak_24h (ties broken by receipts, then payee_id):

| Metric | Value |
|---|---|
| Payees examined | 59 |
| Fraud receivers in baseline | 50 |
| Baseline fraud share | 0.8475 |
| peak_24h cutoff value | 3 |
| Payees with peak_24h above cutoff | 32 (fraud: 30) |
| Payees tied at cutoff | 35 (fraud: 21) |
| Expected fraud under random tie-breaking | 46.20 |

## Coverage

| Group | Count |
|---|---|
| All fraud receivers before train_end | 145 |
| Excluded because merchant | 12 |
| Excluded because person with fewer than 3 successful receipts | 30 |
| Eligible (clustered) | 103 |
| Captured by the small K-Means cluster | 58 (0.5631 of eligible; 0.4000 of all) |

## Sensitivity (all 7 features; log1p on receipts, unique_payers, median_amount, peak_24h, account_age_days; new_payer_share and follow_share untransformed)

Reported only; not used for selection.

| Metric | Value |
|---|---|
| Silhouette | 0.3093 |
| Small cluster size | 535 |
| Fraud receivers in small cluster | 76 |

## Limitations

- Features use pre-April data only (transactions before train_end); later months are not tested here.
- HDBSCAN does not isolate the same group as the small K-Means cluster, so the separation is method dependent.
- follow_share is 0 where outgoing payments are not observable (payees with no outgoing history in the log); outgoing attempts of any status are counted, while receipts are successful only.
- The separation reflects the simulator's design rules, not real-world fraud receiver behaviour.
- The log1p check changed the groups; see the Sensitivity section.
- Seed stability is not robustness: it measures reproducibility, not whether the grouping holds on new data.
- Payees with outgoing history per cluster: cluster 0: 1000 of 2815; cluster 1: 35 of 59.
