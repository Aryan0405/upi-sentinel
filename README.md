# UPI Sentinel

Scores a UPI payment attempt for fraud risk, gives up to three reasons, and shows alerts in a Streamlit app.

**All data is synthetic.** The results show that the pipeline works on a simulator. They do not show that it would detect real fraud.

## The problem

A payment has to be judged at the moment it is requested, using only what is known then: the request, the account profiles and earlier activity. Each attempt gets one of three decisions: **ALLOW**, **REVIEW** or **BLOCK**.

## Data

100,000 transactions from January to June 2026, with 3,000 payers and 9,210 receivers. About 2% of rows are fraud (2.1% true, 1.8% labelled). Details are in [DATA_README.md](DATA_README.md).

| Split | Period | Rows | Used for |
|---|---|---|---|
| Train | before 1 April | 48,656 | Fitting |
| Validation | April | 16,500 | Early stopping, model choice, thresholds, calibration |
| Test | May and June | 34,844 | Final evaluation |

- `is_fraud` is the observed, noisy label. Models are fitted and chosen on it.
- `true_is_fraud` (in `data/ground_truth.csv`) is the simulator's truth. It is used only for evaluation and for checking clusters, never as a feature.

## Architecture

```mermaid
flowchart TD
    A[Transactions, users, payees] --> B[load.py: validate and sort]
    B --> C[features.py: 32 features from the request and earlier activity]
    C --> D[train.py: rules, logistic, random forest, LightGBM]
    D --> E[evaluate.py: thresholds and calibration on April]
    E --> F[evaluate.py --final: May and June]
    E --> G[score.py: score one payment]
    C --> G
    H[explain.py: SHAP reasons] --> G
    H --> F
    G --> I[Streamlit app]
    F --> J[reports/]
    J --> I
    B --> K[cluster.py: receiver clustering]
    C --> M[anomaly.py: Isolation Forest comparison]
    K --> J
    M --> J
```

- Features for a payment use only earlier payments, ordered by time and transaction ID.
- Training and the app use the same `FeatureStore`. A test replays every test payment one at a time and checks that features and scores equal the batch values.
- Thresholds are set on April's raw scores: BLOCK for the top 0.5%, REVIEW for the rest of the top 2%.
- The probability shown in the app is calibrated (isotonic regression) for display only. Decisions use the raw score.

## Setup

Developed with Python 3.13. Package versions are pinned in `requirements.txt`.

```powershell
git clone https://github.com/Aryan0405/upi-sentinel.git
cd upi-sentinel
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On Linux or macOS, activate with `source .venv/bin/activate`. If Windows Application Control blocks DLLs inside the virtual environment, use an interpreter that is allowed to load them.

## Commands, in order

```powershell
python -m src.load        # check the data
python -m src.features    # build data/features.parquet
python -m src.train       # compare and save models
python -m src.anomaly     # anomaly detection comparison
python -m src.cluster     # receiver clustering
python -m src.evaluate    # thresholds and calibrator (dry run on April)
pytest                    # needs the files built above
streamlit run app/streamlit_app.py
```

- `models/` and `data/features.parquet` are not in the repository, so build them before running the tests or the app.
- `python -m src.evaluate` writes `reports/dryrun/`, which does not need to be committed.
- `python -m src.evaluate --final` produced the test results. It refuses to run while `reports/results.md` exists, so that the test set is not re-scored casually.

## App

| Page | What it does |
|---|---|
| Replay | Steps through May and June payments: score first, then add to history |
| Alerts | REVIEW and BLOCK cases from the replay, with filters and reasons |
| Try a payment | Scores a made-up payment against the history so far, without saving it |
| Performance | Tables and plots from `reports/` |
| Receivers | Receiver clustering results |

## Results

### Model choice (validation, April, `is_fraud`)

| Model | PR-AUC |
|---|---|
| LightGBM | **0.7482** |
| Random forest | 0.7123 |
| Logistic regression | 0.6271 |
| Rules | 0.1702 |

Adding feature groups one at a time:

| Features used | PR-AUC |
|---|---|
| Request only | 0.2296 |
| + payer history | 0.4347 |
| + novelty (new receiver, device, city) | 0.4897 |
| + receiver history | 0.7283 |
| + money flow | 0.7482 |
| + payer profile | 0.7482 |

Receiver history made the largest difference. Payer profile features added nothing measurable.

### Test (May and June)

95% bootstrap intervals in brackets. Full tables are in [reports/results.md](reports/results.md).

| Measure | `is_fraud` | `true_is_fraud` |
|---|---|---|
| PR-AUC, LightGBM | 0.726 [0.684, 0.769] | 0.869 [0.836, 0.896] |
| PR-AUC, rules | 0.116 | 0.135 |
| Precision, BLOCK + REVIEW | 0.570 | 0.688 |
| Recall, BLOCK + REVIEW | 0.793 | 0.832 |
| Rupee-weighted recall, BLOCK + REVIEW | 0.902 | 0.924 |
| Precision, BLOCK only | 0.901 | 0.996 |
| Recall, BLOCK only | 0.357 | 0.342 |

Recall by fraud type (`true_is_fraud`, any alert):

| Fraud type | Caught | Recall |
|---|---|---|
| Account takeover | 169 of 175 | 0.97 |
| Mule forwarding | 143 of 160 | 0.89 |
| Fake merchant | 60 of 68 | 0.88 |
| Remote access | 72 of 87 | 0.83 |
| Social engineering | 66 of 94 | 0.70 |
| QR scam | 54 of 94 | 0.57 |

![Precision and recall on the test period](reports/pr_curve.png)

![What moves the score, validation sample](reports/shap_summary.png)

## What did not work

- **The alert budget did not hold.** Thresholds aimed to flag 2.0% of payments and flagged 2.35% on test. BLOCK aimed at 0.5% and flagged 0.67%.
- **Anomaly detection added nothing.** Isolation Forest alone scored 0.3459. As an extra feature it gave 0.7392 against 0.7482 without it, and mixing its alerts with the model's lowered both precision and recall. It was not kept ([details](reports/anomaly.md)).
- **QR scams are often missed** (0.57 recall).
- **Receiver clustering is fragile.** K-Means with two groups put 58 fraud receivers in a group of 59. That is 58 of 103 clustered fraud receivers and 58 of 145 overall. Log-transforming the skewed columns changed the groups to 535 receivers with 76 fraud receivers, and HDBSCAN did not find the same group. A simple ranking by peak daily receipts found 50 in its top 59 (about 46 with random tie-breaking) ([details](reports/clusters.md)).

## Limitations

**Data**
- Synthetic data that reflects the simulator's rules. Models largely recover those rules.
- Fraud is heavily enriched (about 2% of rows), so precision here does not carry over to real traffic.
- No delay in fraud labels and no account balances.
- Not tested at real scale.
- Scores do not show real-world ability to detect fraud.
- Known generator bug: 58 training rows (9 payers, none labelled fraud) are dated before the payer's account opening date. Removing the payer account age feature changes validation PR-AUC from 0.7482 to 0.7476. The data was not regenerated.

**Evaluation**
- April was used for early stopping, model choice, thresholds and calibration, so validation figures are optimistic.
- The test set was scored once by an AI reviewer, by accident, before the official run. No code, model or threshold used in the evaluation was changed afterwards.
- False alarm rates differ between cities. The counts are small and there are no per-city intervals, so this neither shows nor rules out bias.

**Explanations and app**
- Reasons are the largest upward SHAP contributions for this model. They are not causes, and they are listed even for allowed payments.
- "The receiver is a person, not a merchant" appears often, which reflects how fraud was simulated.
- The app keeps replay history in memory for one browser session.

## Project layout

```
config.yaml          seed, split dates, alert budgets
generate_data.py     synthetic data generator
data/                input CSV files
src/                 load, features, train, anomaly, cluster, evaluate, explain, score
app/                 Streamlit app
tests/               data, feature and scoring tests
reports/             results and plots
models/              built locally, not committed
```

## How this was built

This project was built with AI assistance. A coding agent (Kilo Code with free models) wrote much of the earlier pipeline. Claude reviewed the work and wrote the explanation module, the scoring module and its tests, the app and this README, and fixed parts of the evaluation code.