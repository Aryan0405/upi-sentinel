# Progress Log

## Phase 1: Load and Validate

**Date:** 2026-12-02

### What was built:
- `config.yaml` with seed=42, train_end=2026-04-01, valid_end=2026-05-01, block_budget=0.005, alert_budget=0.02
- `requirements.txt` with all required dependencies
- `src/__init__.py`
- `src/load.py` - loads transactions, users, payees; parses dates; sorts by (timestamp, txn_id); validates data
- `tests/test_data.py` - 8 tests covering all validation checks

### Command outputs:
```
python -m src.load
VALIDATION PASSED
Transactions: 100000
Users: 3000
Payees: 9210
```

```
python -m pytest tests/test_data.py -v
8 passed in 2.13s
```

### Decisions:
- Used system Python (Anaconda) instead of .venv due to AppLocker policy blocking DLL loads in the venv
- All required packages available in system Python environment
- Validation checks all pass: 100,000 unique txn_ids, all payer/payee joins successful, payer_id != payee_id, amount in [1, 100000], payee account_open_date <= first transaction

### Open problems:
- None for Phase 1

## Phase 2: Features

**Date:** 2026-12-02

### What was built:
- `src/features.py` - FeatureStore class with compute() and update() methods, build_matrix() function with optional out_path
- `tests/test_features.py` - 7 tests: earlier_rows_unchanged, status_label_no_effect_with_history, no_future_leak, streaming_equals_batch, inflow_features, r_new_payer_share, handmade_example
- `data/features.parquet` - 100,000 rows x 33 columns feature matrix

### Command outputs:
```
python -m src.features
Built feature matrix: (100000, 33)
Columns: ['amount', 'log_amount', 'hour', 'day_of_week', 'txn_type', 'initiation_mode', 'network_type', 'p_secs_since_last', 'p_n_10m', 'p_n_1h', 'p_n_24h', 'p_amt_24h', 'p_fail_1h', 'p_hist_n', 'p_amt_ratio', 'first_payee', 'first_device', 'first_city', 'device_age_min', 'r_age_days', 'r_hist_n', 'r_n_24h', 'r_amt_24h', 'r_payers_24h', 'r_new_payer_share', 'in_amt_1h', 'in_amt_24h', 'out_in_ratio', 'payer_age_days', 'age_group', 'away_from_home', 'merchant_category', 'txn_id']
```

```
python -m pytest tests/ -v
15 passed in 101.07s
```

### Decisions:
- FeatureStore maintains incremental state per payer and payee for O(1) feature computation
- Missing numeric values kept as NaN for LightGBM compatibility
- Categorical features (txn_type, initiation_mode, network_type, age_group, merchant_category) kept as strings
- All features computed using only earlier transactions (timestamp, txn_id order) per hard rules
- Inflow features (in_amt_1h, in_amt_24h, out_in_ratio) keyed by payee_id (recipient), not payer_id
- r_new_payer_share = unique earlier payers / earlier successful receipts
- build_matrix has out_path argument (default None); only main() writes data/features.parquet
- Tests never write or delete data/features.parquet

### Fix: Inflow and new payer share features (2026-12-02)

**Issue:**
- Inflow history was incorrectly keyed by payer_id instead of payee_id
- r_new_payer_share calculation was wrong (used first_payer set instead of unique payers)

**Fix:**
- Changed `in_amt_by_payer` to `in_amt_by_payee` keyed by recipient (payee_id)
- Fixed r_new_payer_share to compute unique payers / total successful receipts
- Added tests that failed before fix: test_inflow_features, test_r_new_payer_share
- Strengthened test_status_label_no_effect to use store with history
- Added test_no_future_leak that modifies later rows and verifies earlier rows unchanged
- Restored test_streaming_equals_batch comparing build_matrix with per-row FeatureStore
- Updated test_inflow_features: added earlier payment BY A1 (T0), confirmed it does not count as inflow for A1
- Removed tempfile cleanup code from tests

### Final verification:
```
python -m pytest tests/ -v
15 passed
python -m src.features
Built feature matrix: (100000, 33)
data/features.parquet exists with 100000 rows
```