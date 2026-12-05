"""Score one UPI payment attempt. Never reads ground_truth.csv."""
import json
from functools import lru_cache

import joblib
import pandas as pd

try:
    from src import explain
    from src.evaluate import assign_tier, score_frame
    from src.features import FeatureStore
    from src.load import load_config, load_data
except ImportError:
    import explain
    from evaluate import assign_tier, score_frame
    from features import FeatureStore
    from load import load_config, load_data


@lru_cache(maxsize=1)
def load_models():
    """Return (model artifact, decision thresholds, calibrator), loaded once."""
    try:
        artifact = joblib.load("models/chosen_model.joblib")
        with open("models/decision.json") as f:
            decision = json.load(f)
        calibrator = joblib.load("models/calibrator.joblib")
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"Missing {error.filename}. Run 'python -m src.features', "
            "'python -m src.train', then 'python -m src.evaluate' (without --final)."
        ) from error
    return artifact, decision, calibrator


def score(txn, store):
    """Score a payment against the store's history. Does not update the store.

    txn needs: timestamp, payer_id, payee_id, amount, txn_type, initiation_mode,
    network_type, device_id, txn_city.
    """
    artifact, decision, calibrator = load_models()

    request = dict(txn)
    # compute() reads "status" but no feature uses the current row's status
    request["status"] = None
    features = store.compute(request)

    columns = artifact["feature_columns"]
    raw = score_frame(artifact, pd.DataFrame([features])[columns], columns)
    tier = assign_tier(raw, decision["block_threshold"], decision["alert_threshold"])

    return {
        "score": float(raw[0]),
        "probability": float(calibrator.predict(raw)[0]),
        "decision": str(tier[0]),
        "reasons": explain.reasons(features),
    }


def build_store(transactions=None, users=None, payees=None, before=None):
    """Store holding every transaction before `before` (default: valid_end)."""
    if transactions is None:
        transactions, users, payees = load_data()
    if before is None:
        before = pd.Timestamp(load_config()["valid_end"])
    store = FeatureStore(users, payees)
    history = transactions[transactions["timestamp"] < before]
    for txn in history.to_dict("records"):
        store.update(txn)
    return store