import pandas as pd
import numpy as np
from pathlib import Path


class FeatureStore:
    def __init__(self, users, payees):
        self.users = users.set_index("payer_id")
        self.payees = payees.set_index("payee_id")

        self.payer_txns = {}
        self.payer_success_amt = {}
        self.payer_success_count = {}
        self.payer_devices = {}
        self.payer_cities = {}
        self.payer_first_device_time = {}
        self.payer_payee_success = set()
        self.payee_success_receipts = {}
        self.payee_payers = {}
        self.payee_first_payer = {}
        self.in_amt_by_payer = {}

    def compute(self, txn):
        ts = txn["timestamp"]
        payer = txn["payer_id"]
        payee = txn["payee_id"]
        amount = txn["amount"]
        txn_type = txn["txn_type"]
        initiation_mode = txn["initiation_mode"]
        network_type = txn["network_type"]
        status = txn["status"]
        device_id = txn["device_id"]
        txn_city = txn["txn_city"]

        features = {}

        features["amount"] = amount
        features["log_amount"] = np.log1p(amount)
        features["hour"] = ts.hour
        features["day_of_week"] = ts.dayofweek
        features["txn_type"] = txn_type
        features["initiation_mode"] = initiation_mode
        features["network_type"] = network_type

        payer_hist = self.payer_txns.get(payer, [])
        payer_success = self.payer_success_amt.get(payer, 0.0)
        payer_success_cnt = self.payer_success_count.get(payer, 0)

        if payer_hist:
            last_ts = payer_hist[-1][0]
            features["p_secs_since_last"] = (ts - last_ts).total_seconds()
        else:
            features["p_secs_since_last"] = np.nan

        features["p_n_10m"] = sum(1 for t, _, _ in payer_hist if (ts - t).total_seconds() <= 600)
        features["p_n_1h"] = sum(1 for t, _, _ in payer_hist if (ts - t).total_seconds() <= 3600)
        features["p_n_24h"] = sum(1 for t, _, _ in payer_hist if (ts - t).total_seconds() <= 86400)
        features["p_amt_24h"] = sum(amt for t, amt, st in payer_hist if st == "SUCCESS" and (ts - t).total_seconds() <= 86400)
        features["p_fail_1h"] = sum(1 for t, _, st in payer_hist if st == "FAILED" and (ts - t).total_seconds() <= 3600)
        features["p_hist_n"] = len(payer_hist)

        if payer_success_cnt > 0:
            features["p_amt_ratio"] = amount / (payer_success / payer_success_cnt)
        else:
            features["p_amt_ratio"] = np.nan

        features["first_payee"] = 1 if (payer, payee) not in self.payer_payee_success else 0

        features["first_device"] = 1 if device_id not in self.payer_devices.get(payer, set()) else 0
        features["first_city"] = 1 if txn_city not in self.payer_cities.get(payer, set()) else 0

        if device_id in self.payer_first_device_time.get(payer, {}):
            first_dev_ts = self.payer_first_device_time[payer][device_id]
            features["device_age_min"] = (ts - first_dev_ts).total_seconds() / 60.0
        else:
            features["device_age_min"] = 0.0

        if payee in self.payees.index:
            r_open = self.payees.loc[payee, "account_open_date"]
            features["r_age_days"] = (ts - r_open).days
        else:
            features["r_age_days"] = np.nan

        payee_success = self.payee_success_receipts.get(payee, [])
        features["r_hist_n"] = len(payee_success)

        features["r_n_24h"] = sum(1 for t, _, _ in payee_success if (ts - t).total_seconds() <= 86400)
        features["r_amt_24h"] = sum(amt for t, amt, _ in payee_success if (ts - t).total_seconds() <= 86400)
        features["r_payers_24h"] = len(set(p for t, _, p in payee_success if (ts - t).total_seconds() <= 86400))

        if len(payee_success) > 0:
            first_payer_count = sum(1 for _, _, p in payee_success if (payee, p) in self.payee_first_payer)
            features["r_new_payer_share"] = first_payer_count / len(payee_success)
        else:
            features["r_new_payer_share"] = np.nan

        in_amt_hist = self.in_amt_by_payer.get(payer, [])
        features["in_amt_1h"] = sum(amt for t, amt in in_amt_hist if (ts - t).total_seconds() <= 3600)
        features["in_amt_24h"] = sum(amt for t, amt in in_amt_hist if (ts - t).total_seconds() <= 86400)

        if features["in_amt_24h"] > 0:
            features["out_in_ratio"] = amount / features["in_amt_24h"]
        else:
            features["out_in_ratio"] = np.nan

        if payer in self.users.index:
            u = self.users.loc[payer]
            features["payer_age_days"] = (ts - u["account_open_date"]).days
            features["age_group"] = u["age_group"]
            features["away_from_home"] = 1 if txn_city != u["home_city"] else 0
        else:
            features["payer_age_days"] = np.nan
            features["age_group"] = "unknown"
            features["away_from_home"] = 0

        if payee in self.payees.index:
            pe = self.payees.loc[payee]
            if pe["payee_type"] == "merchant":
                features["merchant_category"] = pe["merchant_category"]
            else:
                features["merchant_category"] = "none"
        else:
            features["merchant_category"] = "none"

        return features

    def update(self, txn):
        ts = txn["timestamp"]
        payer = txn["payer_id"]
        payee = txn["payee_id"]
        amount = txn["amount"]
        status = txn["status"]
        device_id = txn["device_id"]
        txn_city = txn["txn_city"]

        if payer not in self.payer_txns:
            self.payer_txns[payer] = []
            self.payer_success_amt[payer] = 0.0
            self.payer_success_count[payer] = 0
            self.payer_devices[payer] = set()
            self.payer_cities[payer] = set()
            self.payer_first_device_time[payer] = {}

        self.payer_txns[payer].append((ts, amount, status))

        if status == "SUCCESS":
            self.payer_success_amt[payer] += amount
            self.payer_success_count[payer] += 1
            self.payer_payee_success.add((payer, payee))

        self.payer_devices[payer].add(device_id)
        self.payer_cities[payer].add(txn_city)

        if device_id not in self.payer_first_device_time[payer]:
            self.payer_first_device_time[payer][device_id] = ts

        if payee not in self.payee_success_receipts:
            self.payee_success_receipts[payee] = []
            self.payee_payers[payee] = set()
            self.payee_first_payer[payee] = set()

        if status == "SUCCESS":
            self.payee_success_receipts[payee].append((ts, amount, payer))
            self.payee_payers[payee].add(payer)

            if (payee, payer) not in self.payee_first_payer[payee]:
                self.payee_first_payer[payee].add((payee, payer))

        if payer not in self.in_amt_by_payer:
            self.in_amt_by_payer[payer] = []

        if txn["txn_type"] == "P2P" and status == "SUCCESS":
            self.in_amt_by_payer[payer].append((ts, amount))


def build_matrix(transactions, users, payees):
    store = FeatureStore(users, payees)

    feature_rows = []
    for _, txn in transactions.iterrows():
        feats = store.compute(txn)
        feats["txn_id"] = txn["txn_id"]
        feature_rows.append(feats)
        store.update(txn)

    df = pd.DataFrame(feature_rows)
    df.to_parquet("data/features.parquet", index=False)
    return df


def main():
    transactions = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    users = pd.read_csv("data/users.csv", parse_dates=["account_open_date"])
    payees = pd.read_csv("data/payees.csv", parse_dates=["account_open_date"])

    transactions = transactions.sort_values(["timestamp", "txn_id"]).reset_index(drop=True)

    df = build_matrix(transactions, users, payees)
    print(f"Built feature matrix: {df.shape}")
    print(f"Columns: {list(df.columns)}")


if __name__ == "__main__":
    main()