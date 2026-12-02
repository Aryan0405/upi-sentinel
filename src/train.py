import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin

try:
    from src.load import load_config
except ImportError:
    from load import load_config

warnings.filterwarnings("ignore")

CATEGORICAL_FEATURES = [
    "txn_type",
    "initiation_mode",
    "network_type",
    "age_group",
    "merchant_category",
]

SKEWED_NUMERIC = [
    "amount",
    "p_secs_since_last",
    "p_n_10m",
    "p_n_1h",
    "p_n_24h",
    "p_amt_24h",
    "p_fail_1h",
    "p_hist_n",
    "p_amt_ratio",
    "device_age_min",
    "r_age_days",
    "r_hist_n",
    "r_n_24h",
    "r_amt_24h",
    "r_payers_24h",
    "r_new_payer_share",
    "in_amt_1h",
    "in_amt_24h",
    "out_in_ratio",
]

FEATURE_GROUPS = {
    "request": [
        "amount",
        "log_amount",
        "hour",
        "day_of_week",
        "txn_type",
        "initiation_mode",
        "network_type",
    ],
    "payer_history": [
        "p_secs_since_last",
        "p_n_10m",
        "p_n_1h",
        "p_n_24h",
        "p_amt_24h",
        "p_fail_1h",
        "p_hist_n",
        "p_amt_ratio",
    ],
    "novelty": [
        "first_payee",
        "first_device",
        "first_city",
        "device_age_min",
    ],
    "receiver": [
        "r_age_days",
        "r_hist_n",
        "r_n_24h",
        "r_amt_24h",
        "r_payers_24h",
        "r_new_payer_share",
        "merchant_category",
    ],
    "flow": [
        "in_amt_1h",
        "in_amt_24h",
        "out_in_ratio",
    ],
    "profile": [
        "payer_age_days",
        "age_group",
        "away_from_home",
    ],
}

ABLATION_ORDER = ["request", "payer_history", "novelty", "receiver", "flow", "profile"]

SIMPLICITY = {"rules": 0, "logistic": 1, "random_forest": 2, "lightgbm": 3}


class LogColumns(BaseEstimator, TransformerMixin):
    def __init__(self, indices):
        self.indices = indices

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()
        for i in self.indices:
            X[:, i] = np.log1p(X[:, i])
        return X


def load_split():
    config = load_config()
    train_end = pd.Timestamp(config["train_end"])
    valid_end = pd.Timestamp(config["valid_end"])

    features = pd.read_parquet("data/features.parquet")
    transactions = pd.read_csv(
        "data/transactions.csv",
        parse_dates=["timestamp"],
        usecols=["txn_id", "timestamp", "is_fraud"],
    )

    df = features.merge(transactions, on="txn_id", how="left")
    df = df.sort_values(["timestamp", "txn_id"]).reset_index(drop=True)

    feature_columns = [c for c in df.columns if c not in ("txn_id", "timestamp", "is_fraud")]

    train = df[df["timestamp"] < train_end].reset_index(drop=True)
    valid = df[(df["timestamp"] >= train_end) & (df["timestamp"] < valid_end)].reset_index(drop=True)

    return train, valid, feature_columns


def make_preprocessor(numeric_features, categorical_features):
    skewed_idx = [numeric_features.index(c) for c in SKEWED_NUMERIC if c in numeric_features]

    numeric_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("log", LogColumns(skewed_idx)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def make_tree_preprocessor(numeric_features, categorical_features):
    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_features),
            ("cat", categorical_pipe, categorical_features),
        ],
        remainder="drop",
    )


def pr_auc(y_true, y_score):
    return float(average_precision_score(y_true, y_score))


def rules_score(df):
    return (
        df["first_payee"].fillna(0).astype(int)
        + (df["p_amt_ratio"] > 5).fillna(False).astype(int)
        + (df["r_age_days"] < 90).fillna(False).astype(int)
        + (df["p_n_10m"] >= 2).fillna(False).astype(int)
    )


def train_logistic(train, valid, feature_columns, numeric_features):
    cat_features = [c for c in CATEGORICAL_FEATURES if c in feature_columns]
    pre = make_preprocessor(numeric_features, cat_features)
    model = Pipeline(
        [
            ("pre", pre),
            ("clf", LogisticRegression(class_weight="balanced", max_iter=2000)),
        ]
    )
    model.fit(train[feature_columns], train["is_fraud"])
    score = model.predict_proba(valid[feature_columns])[:, 1]
    return model, pr_auc(valid["is_fraud"], score)


def train_random_forest(train, valid, feature_columns, numeric_features, seed):
    cat_features = [c for c in CATEGORICAL_FEATURES if c in feature_columns]
    pre = make_tree_preprocessor(numeric_features, cat_features)
    model = Pipeline(
        [
            ("pre", pre),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=300,
                    min_samples_leaf=5,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    model.fit(train[feature_columns], train["is_fraud"])
    score = model.predict_proba(valid[feature_columns])[:, 1]
    return model, pr_auc(valid["is_fraud"], score)


def prepare_lgbm_frame(df, feature_columns, levels):
    X = df[feature_columns].copy()
    for col in feature_columns:
        if col in levels:
            X[col] = pd.Categorical(X[col], categories=levels[col])
    return X


def train_lightgbm(train, valid, feature_columns, levels, seed, params):
    import lightgbm as lgb

    X_train = prepare_lgbm_frame(train, feature_columns, levels)
    X_valid = prepare_lgbm_frame(valid, feature_columns, levels)
    y_train = train["is_fraud"].to_numpy()
    y_valid = valid["is_fraud"].to_numpy()

    clf = lgb.LGBMClassifier(
        n_estimators=2000,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
        metric="average_precision",
        **params,
    )
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    score = clf.predict_proba(X_valid)[:, 1]
    return {"clf": clf, "feature_columns": feature_columns, "levels": levels}, pr_auc(y_valid, score), clf.best_iteration_


def grid_lightgbm(train, valid, feature_columns, levels, seed):
    results = []
    best = None
    for num_leaves in (7, 15, 31):
        for min_child_samples in (20, 100):
            for learning_rate in (0.02, 0.05):
                for scale_pos_weight in (1, 10):
                    params = {
                        "num_leaves": num_leaves,
                        "min_child_samples": min_child_samples,
                        "learning_rate": learning_rate,
                        "scale_pos_weight": scale_pos_weight,
                    }
                    bundle, score, best_iter = train_lightgbm(
                        train, valid, feature_columns, levels, seed, params
                    )
                    results.append(
                        {
                            "params": params,
                            "pr_auc": score,
                            "best_iteration": best_iter,
                            "bundle": bundle,
                        }
                    )
                    if best is None or score > best["pr_auc"]:
                        best = results[-1]
    return results, best


def ablation(train, valid, feature_columns, levels, seed, params):
    rows = []
    cumulative = []
    for group in ABLATION_ORDER:
        cumulative.extend(FEATURE_GROUPS[group])
        cols = [c for c in feature_columns if c in cumulative]
        sub_levels = {c: levels[c] for c in cols if c in levels}
        _, score, best_iter = train_lightgbm(train, valid, cols, sub_levels, seed, params)
        rows.append(
            {
                "groups": "+".join(ABLATION_ORDER[: ABLATION_ORDER.index(group) + 1]),
                "n_features": len(cols),
                "pr_auc": score,
                "best_iteration": best_iter,
            }
        )
    return rows


def select_model(candidates):
    best_auc = max(c["pr_auc"] for c in candidates)
    eligible = [c for c in candidates if c["pr_auc"] >= best_auc - 0.01]
    chosen = min(eligible, key=lambda c: SIMPLICITY[c["name"]])
    return chosen, best_auc


def write_reports(model_rows, ablation_rows, chosen, best_auc):
    lines = ["# Model comparison", ""]
    lines.append("Trained on the train split (timestamp < 2026-04-01), scored on the validation split (2026-04-01 <= timestamp < 2026-05-01) with PR-AUC against `is_fraud`.")
    lines.append("")
    lines.append("| Model | Validation PR-AUC |")
    lines.append("|---|---|")
    for r in sorted(model_rows, key=lambda r: -r["pr_auc"]):
        lines.append(f"| {r['name']} | {r['pr_auc']:.4f} |")
    lines.append("")
    lines.append(f"Selected model: **{chosen['name']}** (validation PR-AUC {chosen['pr_auc']:.4f}; best overall {best_auc:.4f}; a simpler model within 0.01 is preferred).")
    lines.append("")
    with open("reports/model_comparison.md", "w") as f:
        f.write("\n".join(lines))

    alines = ["# Ablation", ""]
    alines.append("LightGBM with cumulative feature groups, same train/validation split and PR-AUC against `is_fraud`.")
    alines.append("")
    alines.append("| Feature groups | # features | Validation PR-AUC | Best iteration |")
    alines.append("|---|---|---|---|")
    for r in ablation_rows:
        alines.append(f"| {r['groups']} | {r['n_features']} | {r['pr_auc']:.4f} | {r['best_iteration']} |")
    alines.append("")
    with open("reports/ablation.md", "w") as f:
        f.write("\n".join(alines))


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    seed = load_config()["seed"]
    train, valid, feature_columns = load_split()
    numeric_features = [c for c in feature_columns if c not in CATEGORICAL_FEATURES]
    levels = {
        col: sorted(train[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
        if col in feature_columns
    }

    print(f"Train rows: {len(train)}  Validation rows: {len(valid)}  Features: {len(feature_columns)}")

    model_rows = []

    rule_val = rules_score(valid)
    rule_auc = pr_auc(valid["is_fraud"], rule_val)
    model_rows.append({"name": "rules", "pr_auc": rule_auc})
    print(f"Rules validation PR-AUC: {rule_auc:.4f}")

    lr_model, lr_auc = train_logistic(train, valid, feature_columns, numeric_features)
    model_rows.append({"name": "logistic", "pr_auc": lr_auc, "model": lr_model})
    print(f"Logistic validation PR-AUC: {lr_auc:.4f}")

    rf_model, rf_auc = train_random_forest(train, valid, feature_columns, numeric_features, seed)
    model_rows.append({"name": "random_forest", "pr_auc": rf_auc, "model": rf_model})
    print(f"Random forest validation PR-AUC: {rf_auc:.4f}")

    grid, best = grid_lightgbm(train, valid, feature_columns, levels, seed)
    model_rows.append({"name": "lightgbm", "pr_auc": best["pr_auc"], "model": best["bundle"]})
    print(f"LightGBM best validation PR-AUC: {best['pr_auc']:.4f} with {best['params']} (best_iter={best['best_iteration']})")

    chosen, best_auc = select_model(model_rows)
    print(f"Chosen model: {chosen['name']} (validation PR-AUC {chosen['pr_auc']:.4f})")

    abl_rows = ablation(train, valid, feature_columns, levels, seed, best["params"])
    for r in abl_rows:
        print(f"Ablation {r['groups']}: {r['pr_auc']:.4f}")

    write_reports(model_rows, abl_rows, chosen, best_auc)

    with open("models/category_levels.json", "w") as f:
        json.dump(levels, f, indent=2)

    if chosen["name"] == "rules":
        artifact = {
            "name": "rules",
            "model": None,
            "feature_columns": feature_columns,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": numeric_features,
        }
    elif chosen["name"] == "lightgbm":
        artifact = {
            "name": "lightgbm",
            "model": chosen["model"]["clf"],
            "feature_columns": chosen["model"]["feature_columns"],
            "categorical_features": [c for c in CATEGORICAL_FEATURES if c in chosen["model"]["feature_columns"]],
            "numeric_features": [c for c in numeric_features if c in chosen["model"]["feature_columns"]],
            "category_levels": chosen["model"]["levels"],
            "params": best["params"],
            "best_iteration": best["best_iteration"],
        }
    else:
        artifact = {
            "name": chosen["name"],
            "model": chosen["model"],
            "feature_columns": feature_columns,
            "categorical_features": CATEGORICAL_FEATURES,
            "numeric_features": numeric_features,
        }
    joblib.dump(artifact, "models/chosen_model.joblib")

    print("Saved models/chosen_model.joblib, models/category_levels.json, reports/model_comparison.md, reports/ablation.md")


if __name__ == "__main__":
    main()