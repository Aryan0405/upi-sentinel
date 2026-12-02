import pandas as pd
import numpy as np
import sys
sys.path.insert(0, "src")
from features import FeatureStore, build_matrix
from load import load_data


def test_earlier_rows_unchanged():
    transactions, users, payees = load_data()
    store = FeatureStore(users, payees)

    feats_list = []
    for _, txn in transactions.iterrows():
        feats = store.compute(txn)
        feats["txn_id"] = txn["txn_id"]
        feats_list.append(feats)
        store.update(txn)

    df1 = pd.DataFrame(feats_list)

    store2 = FeatureStore(users, payees)
    feats_list2 = []
    for _, txn in transactions.iloc[:5000].iterrows():
        feats = store2.compute(txn)
        feats["txn_id"] = txn["txn_id"]
        feats_list2.append(feats)
        store2.update(txn)

    df2 = pd.DataFrame(feats_list2)

    pd.testing.assert_frame_equal(df1.iloc[:5000].reset_index(drop=True), df2.reset_index(drop=True))


def test_status_label_no_effect():
    transactions, users, payees = load_data()
    store = FeatureStore(users, payees)

    txn = transactions.iloc[100].copy()
    feats_orig = store.compute(txn)

    txn_fail = txn.copy()
    txn_fail["status"] = "FAILED"
    txn_fail["failure_reason"] = "WRONG_PIN"
    feats_fail = store.compute(txn_fail)

    txn_fraud = txn.copy()
    txn_fraud["is_fraud"] = 1
    feats_fraud = store.compute(txn_fraud)

    for k in feats_orig:
        if k not in ["txn_id"]:
            v1 = feats_orig[k]
            v2 = feats_fail[k]
            v3 = feats_fraud[k]
            if isinstance(v1, float) and np.isnan(v1):
                assert np.isnan(v2) and np.isnan(v3), f"NaN mismatch for {k}"
            else:
                assert v1 == v2 == v3, f"Mismatch for {k}: {v1} vs {v2} vs {v3}"


def test_streaming_equals_batch():
    transactions, users, payees = load_data()

    store = FeatureStore(users, payees)
    streaming_feats = []
    for _, txn in transactions.iterrows():
        feats = store.compute(txn)
        feats["txn_id"] = txn["txn_id"]
        streaming_feats.append(feats)
        store.update(txn)
    df_stream = pd.DataFrame(streaming_feats)

    df_batch = build_matrix(transactions, users, payees)

    pd.testing.assert_frame_equal(df_stream.reset_index(drop=True), df_batch.reset_index(drop=True))


def test_handmade_example():
    users = pd.DataFrame({
        "payer_id": ["A1", "A2"],
        "age_group": ["25-35", "35-45"],
        "home_city": ["Delhi", "Mumbai"],
        "account_open_date": pd.to_datetime(["2025-01-01", "2025-01-01"])
    })

    payees = pd.DataFrame({
        "payee_id": ["B1", "B2"],
        "payee_type": ["person", "merchant"],
        "merchant_category": ["", "food"],
        "payee_city": ["Delhi", "Mumbai"],
        "payee_bank": ["HDFC", "ICICI"],
        "account_open_date": pd.to_datetime(["2025-01-01", "2025-01-01"])
    })

    transactions = pd.DataFrame({
        "txn_id": ["T1", "T2", "T3", "T4", "T5"],
        "timestamp": pd.to_datetime([
            "2026-01-01 10:00:00",
            "2026-01-01 10:05:00",
            "2026-01-01 10:10:00",
            "2026-01-01 10:15:00",
            "2026-01-01 10:20:00"
        ]),
        "payer_id": ["A1", "A1", "A1", "A2", "A1"],
        "payee_id": ["B1", "B1", "B2", "B1", "B1"],
        "txn_type": ["P2P", "P2P", "P2M", "P2P", "P2P"],
        "initiation_mode": ["vpa_id", "vpa_id", "qr_scan", "vpa_id", "vpa_id"],
        "amount": [100.0, 200.0, 500.0, 300.0, 400.0],
        "status": ["SUCCESS", "SUCCESS", "SUCCESS", "SUCCESS", "SUCCESS"],
        "failure_reason": ["", "", "", "", ""],
        "payer_bank": ["HDFC", "HDFC", "HDFC", "SBI", "HDFC"],
        "psp_app": ["GPay", "GPay", "GPay", "PhonePe", "GPay"],
        "device_id": ["D1", "D1", "D1", "D2", "D1"],
        "device_os": ["Android", "Android", "Android", "iOS", "Android"],
        "network_type": ["4G", "4G", "4G", "5G", "4G"],
        "txn_city": ["Delhi", "Delhi", "Mumbai", "Mumbai", "Delhi"],
        "latitude": [28.6, 28.6, 19.1, 19.1, 28.6],
        "longitude": [77.2, 77.2, 72.9, 72.9, 77.2],
        "is_fraud": [0, 0, 0, 0, 0]
    })

    store = FeatureStore(users, payees)

    feats_t1 = store.compute(transactions.iloc[0])
    store.update(transactions.iloc[0])

    assert feats_t1["p_hist_n"] == 0
    assert feats_t1["first_payee"] == 1
    assert feats_t1["first_device"] == 1
    assert feats_t1["first_city"] == 1
    assert feats_t1["device_age_min"] == 0

    feats_t2 = store.compute(transactions.iloc[1])
    store.update(transactions.iloc[1])

    assert feats_t2["p_hist_n"] == 1
    assert feats_t2["first_payee"] == 0
    assert feats_t2["first_device"] == 0
    assert feats_t2["first_city"] == 0
    assert feats_t2["p_n_10m"] == 1

    feats_t3 = store.compute(transactions.iloc[2])
    store.update(transactions.iloc[2])

    assert feats_t3["first_payee"] == 1
    assert feats_t3["merchant_category"] == "food"

    feats_t4 = store.compute(transactions.iloc[3])
    store.update(transactions.iloc[3])

    assert feats_t4["p_hist_n"] == 0
    assert feats_t4["r_hist_n"] == 2

    feats_t5 = store.compute(transactions.iloc[4])
    store.update(transactions.iloc[4])

    assert feats_t5["p_hist_n"] == 3
    assert feats_t5["p_n_24h"] == 3
    assert feats_t5["p_amt_24h"] == 800.0
    assert feats_t5["r_n_24h"] == 3
    assert feats_t5["r_amt_24h"] == 600.0
    assert feats_t5["r_payers_24h"] == 2

    print("All handmade example tests passed!")


if __name__ == "__main__":
    test_earlier_rows_unchanged()
    print("test_earlier_rows_unchanged passed")
    test_status_label_no_effect()
    print("test_status_label_no_effect passed")
    test_streaming_equals_batch()
    print("test_streaming_equals_batch passed")
    test_handmade_example()
    print("All tests passed!")