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