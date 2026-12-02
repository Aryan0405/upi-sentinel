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
- `src/features.py` - FeatureStore class with compute() and update() methods, build_matrix() function
- `tests/test_features.py` - 4 tests covering: earlier rows unchanged, status/label no effect, streaming equals batch, handmade example
- `data/features.parquet` - 100,000 rows x 33 columns feature matrix

### Command outputs:
```
python -m src.features
Built feature matrix: (100000, 33)
Columns: ['amount', 'log_amount', 'hour', 'day_of_week', 'txn_type', 'initiation_mode', 'network_type', 'p_secs_since_last', 'p_n_10m', 'p_n_1h', 'p_n_24h', 'p_amt_24h', 'p_fail_1h', 'p_hist_n', 'p_amt_ratio', 'first_payee', 'first_device', 'first_city', 'device_age_min', 'r_age_days', 'r_hist_n', 'r_n_24h', 'r_amt_24h', 'r_payers_24h', 'r_new_payer_share', 'in_amt_1h', 'in_amt_24h', 'out_in_ratio', 'payer_age_days', 'age_group', 'away_from_home', 'merchant_category', 'txn_id']
```

```
python -m pytest tests/test_features.py -v
4 passed in 105.35s
```

### Decisions:
- FeatureStore maintains incremental state per payer and payee for O(1) feature computation
- Missing numeric values kept as NaN for LightGBM compatibility
- Categorical features (txn_type, initiation_mode, network_type, age_group, merchant_category) kept as strings
- All features computed using only earlier transactions (timestamp, txn_id order) per hard rules

### Open problems:
- None for Phase 2