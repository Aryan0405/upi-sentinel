import pandas as pd
import numpy as np
import sys
sys.path.insert(0, "src")
from load import load_data, validate_data


def test_load_and_validate():
    transactions, users, payees = load_data()
    errors = validate_data(transactions, users, payees)
    assert not errors, f"Validation errors: {errors}"


def test_unique_txn_ids():
    transactions, _, _ = load_data()
    assert transactions["txn_id"].nunique() == 100_000


def test_payer_join():
    transactions, users, _ = load_data()
    merged = transactions.merge(users, on="payer_id", how="left")
    assert merged["age_group"].notna().all()


def test_payee_join():
    transactions, _, payees = load_data()
    merged = transactions.merge(payees, on="payee_id", how="left")
    assert merged["payee_type"].notna().all()


def test_payer_ne_payee():
    transactions, _, _ = load_data()
    assert (transactions["payer_id"] != transactions["payee_id"]).all()


def test_amount_range():
    transactions, _, _ = load_data()
    assert (transactions["amount"] >= 1).all()
    assert (transactions["amount"] <= 100_000).all()


def test_payee_account_open_before_first_txn():
    transactions, _, payees = load_data()
    payee_first_txn = transactions.groupby("payee_id")["timestamp"].min().reset_index()
    payee_first_txn.columns = ["payee_id", "first_txn_time"]
    payee_check = payees.merge(payee_first_txn, on="payee_id", how="left")
    payee_check = payee_check.dropna(subset=["first_txn_time"])
    assert (payee_check["account_open_date"] <= payee_check["first_txn_time"]).all()


def test_sorted_by_timestamp_txn_id():
    transactions, _, _ = load_data()
    assert transactions["timestamp"].is_monotonic_increasing
    same_time = transactions[transactions["timestamp"].duplicated(keep=False)]
    if len(same_time) > 0:
        assert same_time["txn_id"].is_monotonic_increasing