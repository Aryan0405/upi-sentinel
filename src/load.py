import pandas as pd
import numpy as np
import yaml
from pathlib import Path


def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def load_data():
    config = load_config()
    transactions = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    users = pd.read_csv("data/users.csv", parse_dates=["account_open_date"])
    payees = pd.read_csv("data/payees.csv", parse_dates=["account_open_date"])

    transactions = transactions.sort_values(["timestamp", "txn_id"]).reset_index(drop=True)

    return transactions, users, payees


def validate_data(transactions, users, payees):
    errors = []

    if transactions["txn_id"].nunique() != 100_000:
        errors.append(f"Expected 100,000 unique txn_id, got {transactions['txn_id'].nunique()}")

    merged = transactions.merge(users, on="payer_id", how="left")
    if merged["age_group"].isna().any():
        missing = merged[merged["age_group"].isna()]["payer_id"].unique()
        errors.append(f"Missing users for payer_ids: {missing[:10]}")

    merged = transactions.merge(payees, on="payee_id", how="left")
    if merged["payee_type"].isna().any():
        missing = merged[merged["payee_type"].isna()]["payee_id"].unique()
        errors.append(f"Missing payees for payee_ids: {missing[:10]}")

    if (transactions["payer_id"] == transactions["payee_id"]).any():
        errors.append("Found rows where payer_id == payee_id")

    if not ((transactions["amount"] >= 1) & (transactions["amount"] <= 100_000)).all():
        errors.append("Amount out of range [1, 100000]")

    payee_first_txn = transactions.groupby("payee_id")["timestamp"].min().reset_index()
    payee_first_txn.columns = ["payee_id", "first_txn_time"]
    payee_check = payees.merge(payee_first_txn, on="payee_id", how="left")
    payee_check = payee_check.dropna(subset=["first_txn_time"])
    if (payee_check["account_open_date"] > payee_check["first_txn_time"]).any():
        bad = payee_check[payee_check["account_open_date"] > payee_check["first_txn_time"]]
        errors.append(f"Payee account_open_date after first transaction: {bad['payee_id'].tolist()[:10]}")

    return errors


def main():
    transactions, users, payees = load_data()
    errors = validate_data(transactions, users, payees)

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(f"  - {e}")
        return 1
    else:
        print("VALIDATION PASSED")
        print(f"Transactions: {len(transactions)}")
        print(f"Users: {len(users)}")
        print(f"Payees: {len(payees)}")
        return 0


if __name__ == "__main__":
    exit(main())