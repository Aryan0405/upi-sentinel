"""Streaming (app) scoring must equal batch scoring. Writes no files."""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from src.evaluate import assign_tier, score_frame
from src.load import load_config, load_data
from src.score import build_store, load_models, score

TOL = 1e-10
SAMPLE_SIZE = 100
REASONS = ["reason_1", "reason_2", "reason_3"]


def state(store):
    """Deep copy of everything update() can change."""
    return copy.deepcopy({k: v for k, v in vars(store).items() if k not in ("users", "payees")})


@pytest.fixture(scope="module")
def data():
    transactions, users, payees = load_data()
    valid_end = pd.Timestamp(load_config()["valid_end"])
    return transactions, users, payees, transactions[transactions["timestamp"] >= valid_end]


@pytest.fixture(scope="module")
def replay(data):
    """Walk the whole test period once: compute or score, then update."""
    transactions, users, payees, test = data
    seed = load_config()["seed"]
    rng = np.random.default_rng(seed)
    sample = set(rng.choice(test["txn_id"].to_numpy(), SAMPLE_SIZE, replace=False))
    alerts = set(pd.read_csv("reports/alerts.csv")["txn_id"])

    store = build_store(transactions, users, payees)
    features, scored = {}, {}
    for txn in test.to_dict("records"):
        txn_id = txn["txn_id"]
        features[txn_id] = store.compute(txn)
        if txn_id in sample or txn_id in alerts:
            scored[txn_id] = score(txn, store)
        store.update(txn)
    streamed = pd.DataFrame.from_dict(features, orient="index")
    return streamed, scored, sample


@pytest.fixture(scope="module")
def batch(data):
    test = data[3]
    artifact, decision, calibrator = load_models()
    columns = artifact["feature_columns"]
    matrix = pd.read_parquet("data/features.parquet").set_index("txn_id").loc[test["txn_id"]]
    raw = score_frame(artifact, matrix, columns)
    result = pd.DataFrame(
        {
            "score": raw,
            "probability": calibrator.predict(raw),
            "decision": assign_tier(raw, decision["block_threshold"], decision["alert_threshold"]),
        },
        index=matrix.index,
    )
    return matrix, result, columns


def test_every_test_row_has_the_batch_features(replay, batch):
    streamed = replay[0]
    matrix, _, columns = batch
    assert len(streamed) == len(matrix)
    pd.testing.assert_frame_equal(
        streamed.loc[matrix.index, columns],
        matrix[columns],
        check_dtype=False,
        check_names=False,
        rtol=0,
        atol=TOL,
    )


def test_every_test_row_has_the_batch_score(replay, batch):
    streamed = replay[0]
    matrix, expected, columns = batch
    artifact = load_models()[0]
    raw = score_frame(artifact, streamed.loc[matrix.index], columns)
    np.testing.assert_allclose(raw, expected["score"], rtol=0, atol=TOL)


def test_score_function_matches_batch_on_sample(replay, batch):
    _, scored, sample = replay
    expected = batch[1]
    compared = 0
    for txn_id in sample:
        got, want = scored[txn_id], expected.loc[txn_id]
        assert got["score"] == pytest.approx(want["score"], abs=TOL), txn_id
        assert got["probability"] == pytest.approx(want["probability"], abs=TOL), txn_id
        assert got["decision"] == want["decision"], txn_id
        compared += 1
    assert compared == SAMPLE_SIZE


def test_score_function_matches_saved_alerts(replay):
    scored = replay[1]
    alerts = pd.read_csv("reports/alerts.csv")
    compared = 0
    for row in alerts.to_dict("records"):
        got = scored[row["txn_id"]]
        assert got["score"] == pytest.approx(row["score"], abs=TOL), row["txn_id"]
        assert got["decision"] == row["tier"], row["txn_id"]
        assert got["reasons"] == [row[c] for c in REASONS if isinstance(row[c], str)], row["txn_id"]
        compared += 1
    assert compared == len(alerts)


def row_with_history(data):
    """A test row whose payer and payee both have earlier activity."""
    transactions, users, payees, test = data
    store = build_store(transactions, users, payees)
    for txn in test.to_dict("records"):
        if store.payer_txns.get(txn["payer_id"]) and store.payee_success_receipts.get(txn["payee_id"]):
            return store, txn
    raise AssertionError("no test row with payer and payee history")


def test_score_does_not_change_the_store(data):
    store, txn = row_with_history(data)
    before = state(store)
    score(txn, store)
    assert state(store) == before


def test_store_check_detects_a_change(data):
    store, txn = row_with_history(data)
    before = state(store)
    store.update(txn)
    assert state(store) != before


def test_current_status_does_not_matter(data):
    store, txn = row_with_history(data)
    results = [score({**txn, "status": s}, store) for s in ("SUCCESS", "FAILED")]
    no_status = {k: v for k, v in txn.items() if k not in ("status", "failure_reason", "is_fraud")}
    results.append(score(no_status, store))
    assert results[0] == results[1] == results[2]