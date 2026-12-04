"""SHAP explanations for the chosen model. Never reads ground truth."""
import os

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

try:
    from src.load import load_config
    from src.train import load_split, prepare_lgbm_frame
except ImportError:
    from load import load_config
    from train import load_split, prepare_lgbm_frame

_CACHE = None

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NEW_DEVICE = "This device is new for this payer."


def _load():
    global _CACHE
    if _CACHE is None:
        artifact = joblib.load("models/chosen_model.joblib")
        if artifact["name"] != "lightgbm":
            raise ValueError("explain.py supports the LightGBM model only")
        _CACHE = (artifact, shap.TreeExplainer(artifact["model"]), artifact["feature_columns"])
    return _CACHE


def _shap_matrix(frame):
    artifact, explainer, cols = _load()
    X = prepare_lgbm_frame(frame, cols, artifact["category_levels"])
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1]
    return X, np.asarray(values)


def _count(v, noun):
    n = int(v)
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _money(v):
    return f"Rs {float(v):,.0f}"


def _words(v):
    return str(v).replace("_", " ")


def _flag(yes, no):
    return lambda v: yes if int(v) == 1 else no


# feature name -> (sentence for a value, sentence when the value is missing)
TEMPLATES = {
    "amount": (lambda v: f"The payment amount is {_money(v)}.", "The payment amount is not available."),
    "hour": (lambda v: f"The payment was made in the {int(v):02d}:00 hour.", "The payment hour is not available."),
    "day_of_week": (lambda v: f"The payment was made on a {DAYS[int(v)]}.", "The payment day is not available."),
    "txn_type": (lambda v: f"The payment type is {v}.", "The payment type is not available."),
    "initiation_mode": (lambda v: f"The payment was started by {_words(v)}.", "The way the payment was started is not available."),
    "network_type": (lambda v: f"The payment used a {v} network.", "The network type is not available."),
    "p_secs_since_last": (lambda v: f"The payer's previous attempt was {_count(v, 'second')} earlier.", "The payer has no earlier payment attempt."),
    "p_n_10m": (lambda v: f"The payer made {_count(v, 'earlier attempt')} in the last 10 minutes.", "Attempts in the last 10 minutes are not available."),
    "p_n_1h": (lambda v: f"The payer made {_count(v, 'earlier attempt')} in the last hour.", "Attempts in the last hour are not available."),
    "p_n_24h": (lambda v: f"The payer made {_count(v, 'earlier attempt')} in the last 24 hours.", "Attempts in the last 24 hours are not available."),
    "p_amt_24h": (lambda v: f"The payer sent {_money(v)} in the previous 24 hours.", "Money sent in the previous 24 hours is not available."),
    "p_fail_1h": (lambda v: f"The payer had {_count(v, 'failed attempt')} in the last hour.", "Failed attempts in the last hour are not available."),
    "p_hist_n": (lambda v: f"The payer has {_count(v, 'earlier attempt')} on record.", "The payer's history is not available."),
    "p_amt_ratio": (lambda v: f"The amount is {float(v):.1f} times the payer's average successful payment.", "The payer has no earlier successful payment to compare the amount with."),
    "first_payee": (_flag("The payer has never successfully paid this receiver before.", "The payer has paid this receiver before."), "Earlier payments to this receiver are not available."),
    "first_device": (_flag(NEW_DEVICE, "The payer has used this device before."), "Device history is not available."),
    "first_city": (_flag("This city is new for this payer.", "The payer has made attempts from this city before."), "City history is not available."),
    "device_age_min": (lambda v: f"The payer first used this device {_count(v, 'minute')} ago.", "The age of this device is not available."),
    "r_age_days": (lambda v: f"The receiver's account is {_count(v, 'day')} old.", "The age of the receiver's account is not available."),
    "r_hist_n": (lambda v: f"The receiver has {_count(v, 'earlier successful receipt')}.", "The receiver's history is not available."),
    "r_n_24h": (lambda v: f"The receiver got {_count(v, 'payment')} in the previous 24 hours.", "The receiver's recent payments are not available."),
    "r_amt_24h": (lambda v: f"The receiver got {_money(v)} in the previous 24 hours.", "The receiver's recent money in is not available."),
    "r_payers_24h": (lambda v: f"The receiver was paid by {_count(v, 'different payer')} in the previous 24 hours.", "The receiver's recent payers are not available."),
    "r_new_payer_share": (lambda v: f"{float(v):.0%} of the receiver's earlier receipts came from a first-time payer.", "The receiver has no earlier successful receipt."),
    "in_amt_1h": (lambda v: f"The payer received {_money(v)} in the previous hour.", "Money received in the previous hour is not available."),
    "in_amt_24h": (lambda v: f"The payer received {_money(v)} in the previous 24 hours.", "Money received in the previous 24 hours is not available."),
    "out_in_ratio": (lambda v: f"The amount is {float(v):.1f} times the money the payer received in the previous 24 hours.", "The payer received no money in the previous 24 hours."),
    "payer_age_days": (lambda v: f"The payer's account is {_count(v, 'day')} old.", "The age of the payer's account is not available."),
    "age_group": (lambda v: f"The payer is in the {v} age group.", "The payer's age group is not available."),
    "away_from_home": (_flag("The payment was made outside the payer's home city.", "The payment was made in the payer's home city."), "The payer's location is not available."),
    "merchant_category": (lambda v: "The receiver is a person, not a merchant." if v == "none" else f"The receiver is a {v} merchant.", "The receiver category is not available."),
}


def sentence(name, features):
    value = features.get(name)
    present, missing = TEMPLATES[name]
    if pd.isna(value):
        return missing
    # device_age_min is 0 by definition for a device the payer has not used
    if name == "device_age_min" and features.get("first_device") == 1:
        return NEW_DEVICE
    return present(value)


def _pick(contributions, features):
    totals = dict(contributions)
    # amount and log_amount are one piece of information
    totals["amount"] = totals.get("amount", 0.0) + totals.pop("log_amount", 0.0)
    out = []
    for name, value in sorted(totals.items(), key=lambda t: -t[1]):
        if value <= 0 or len(out) == 3:
            break
        text = sentence(name, features)
        if text not in out:
            out.append(text)
    return out


def reasons(features):
    """Up to three sentences for the largest positive SHAP contributions."""
    cols = _load()[2]
    frame = pd.DataFrame([{c: features.get(c, np.nan) for c in cols}])
    _, values = _shap_matrix(frame)
    return _pick(zip(cols, values[0]), features)


def shap_summary_plot(sample):
    X, values = _shap_matrix(sample)
    plt.figure()
    shap.summary_plot(values, X, show=False)
    plt.tight_layout()
    return plt.gcf()


def write_alerts_csv(df, scores, calibrated, tiers, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    positions = np.flatnonzero(tiers != "ALLOW")
    columns = ["txn_id", "score", "calibrated_probability", "tier", "reason_1", "reason_2", "reason_3"]
    rows = []
    for i in positions:
        row = df.iloc[i]
        found = reasons(row.to_dict())
        found += [""] * (3 - len(found))
        rows.append([row["txn_id"], float(scores[i]), float(calibrated[i]), tiers[i], *found])
    out = pd.DataFrame(rows, columns=columns)
    out.to_csv(os.path.join(out_dir, "alerts.csv"), index=False)
    return out


if __name__ == "__main__":
    valid = load_split()[1]
    rng = np.random.default_rng(load_config()["seed"])
    sample = valid.iloc[rng.choice(len(valid), size=min(500, len(valid)), replace=False)]
    figure = shap_summary_plot(sample)
    os.makedirs("reports", exist_ok=True)
    figure.savefig("reports/shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close(figure)
    print("Saved reports/shap_summary.png")