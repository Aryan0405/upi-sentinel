import json
import os
import warnings

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

try:
    from src.load import load_config
    from src.train import (
        CATEGORICAL_FEATURES,
        load_split,
        make_preprocessor,
        prepare_lgbm_frame,
    )
except ImportError:
    from load import load_config
    from train import (
        CATEGORICAL_FEATURES,
        load_split,
        make_preprocessor,
        prepare_lgbm_frame,
    )

warnings.filterwarnings("ignore")


def pr_auc(y_true, y_score):
    return float(average_precision_score(y_true, y_score))


def top_k_mask(scores, k):
    order = np.argsort(-scores, kind="stable")
    mask = np.zeros(len(scores), dtype=bool)
    if k > 0:
        mask[order[:k]] = True
    return mask


def precision_recall(mask, y_true):
    tp = int((mask & (y_true == 1)).sum())
    flagged = int(mask.sum())
    total = int((y_true == 1).sum())
    precision = tp / flagged if flagged else 0.0
    recall = tp / total if total else 0.0
    return precision, recall, flagged


def build_union(sup_scores, anom_scores, total_budget):
    n = len(sup_scores)
    sup_order = np.argsort(-sup_scores, kind="stable")
    anom_order = np.argsort(-anom_scores, kind="stable")
    half = total_budget // 2

    mask = np.zeros(n, dtype=bool)
    for idx in sup_order[:half]:
        mask[idx] = True
    for idx in anom_order[:half]:
        mask[idx] = True

    si = half
    ai = half
    turn = 0
    while int(mask.sum()) < total_budget and (si < n or ai < n):
        if turn == 0:
            if si < n:
                idx = sup_order[si]
                si += 1
                if not mask[idx]:
                    mask[idx] = True
            turn = 1
        else:
            if ai < n:
                idx = anom_order[ai]
                ai += 1
                if not mask[idx]:
                    mask[idx] = True
            turn = 0
    return mask


def supervised_scores(artifact, valid, feature_columns):
    name = artifact["name"]
    if name == "lightgbm":
        X_valid = prepare_lgbm_frame(valid, artifact["feature_columns"], artifact["category_levels"])
        return artifact["model"].predict_proba(X_valid)[:, 1]
    return artifact["model"].predict_proba(valid[feature_columns])[:, 1]


def supervised_with_anomaly(artifact, train, valid, feature_columns, levels, anom_train, anom_valid, y_valid, seed):
    name = artifact["name"]
    if name != "lightgbm":
        return None, float("nan"), None
    import lightgbm as lgb

    X_train = prepare_lgbm_frame(train, artifact["feature_columns"], artifact["category_levels"]).copy()
    X_valid = prepare_lgbm_frame(valid, artifact["feature_columns"], artifact["category_levels"]).copy()
    X_train["anomaly_score"] = anom_train
    X_valid["anomaly_score"] = anom_valid

    clf = lgb.LGBMClassifier(
        n_estimators=2000,
        random_state=seed,
        n_jobs=1,
        verbose=-1,
        metric="average_precision",
        **artifact["params"],
    )
    clf.fit(
        X_train,
        train["is_fraud"].to_numpy(),
        eval_set=[(X_valid, y_valid)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    score = clf.predict_proba(X_valid)[:, 1]
    return clf, pr_auc(y_valid, score), clf.best_iteration_


def main():
    os.makedirs("reports", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    config = load_config()
    seed = config["seed"]
    alert_budget = config["alert_budget"]

    train, valid, feature_columns = load_split()
    numeric_features = [c for c in feature_columns if c not in CATEGORICAL_FEATURES]
    cat_features = [c for c in CATEGORICAL_FEATURES if c in feature_columns]

    artifact = joblib.load("models/chosen_model.joblib")
    y_valid = valid["is_fraud"].to_numpy()

    sup_score = supervised_scores(artifact, valid, feature_columns)
    sup_auc = pr_auc(y_valid, sup_score)
    print(f"Supervised ({artifact['name']}) validation PR-AUC: {sup_auc:.4f}")

    pre = make_preprocessor(numeric_features, cat_features)
    X_train_pre = pre.fit_transform(train[feature_columns])
    X_valid_pre = pre.transform(valid[feature_columns])

    iso = IsolationForest(n_estimators=300, random_state=seed, n_jobs=1)
    iso.fit(X_train_pre)
    anom_train = -iso.score_samples(X_train_pre)
    anom_valid = -iso.score_samples(X_valid_pre)
    anom_auc = pr_auc(y_valid, anom_valid)
    print(f"Anomaly alone validation PR-AUC: {anom_auc:.4f}")

    sup_anom_clf, sup_anom_auc, sup_anom_iter = supervised_with_anomaly(
        artifact, train, valid, feature_columns, None, anom_train, anom_valid, y_valid, seed
    )
    if sup_anom_clf is not None:
        print(f"Supervised + anomaly validation PR-AUC: {sup_anom_auc:.4f} (best_iter={sup_anom_iter})")
    else:
        print("Supervised + anomaly: not available for non-LightGBM chosen model")

    n = len(y_valid)
    total_budget = int(round(alert_budget * n))
    half = total_budget // 2

    sup_mask = top_k_mask(sup_score, total_budget)
    sup_p, sup_r, sup_flagged = precision_recall(sup_mask, y_valid)

    union_mask = build_union(sup_score, anom_valid, total_budget)
    union_p, union_r, union_flagged = precision_recall(union_mask, y_valid)

    print(f"Supervised alone at {alert_budget:.0%}: precision={sup_p:.4f} recall={sup_r:.4f} flagged={sup_flagged}")
    print(f"Union (half/half) at {alert_budget:.0%}: precision={union_p:.4f} recall={union_r:.4f} flagged={union_flagged}")

    keep = sup_anom_clf is not None and sup_anom_auc > sup_auc + 0.01

    lines = ["# Anomaly detection", ""]
    lines.append("Isolation Forest (300 trees) fit on the train split without labels, using the logistic preprocessing from `src/train.py`. Validation split only (2026-04-01 <= timestamp < 2026-05-01); the test split is not scored and `ground_truth.csv` is not loaded.")
    lines.append("")
    lines.append("## PR-AUC on validation (`is_fraud`)")
    lines.append("")
    lines.append("| Variant | Validation PR-AUC |")
    lines.append("|---|---|")
    lines.append(f"| Supervised alone ({artifact['name']}) | {sup_auc:.4f} |")
    lines.append(f"| Anomaly score alone | {anom_auc:.4f} |")
    if sup_anom_clf is not None:
        lines.append(f"| Supervised + anomaly score as feature | {sup_anom_auc:.4f} |")
    else:
        lines.append("| Supervised + anomaly score as feature | n/a (chosen model is not LightGBM) |")
    lines.append("")
    lines.append(f"## Alert lists at {alert_budget:.0%} total budget")
    lines.append("")
    lines.append(f"Total budget = {total_budget} rows. The union takes the top {half} rows from each list, then fills the remaining slots by alternating the next-highest supervised and anomaly rows (skipping duplicates) until it reaches exactly {total_budget}.")
    lines.append("")
    lines.append("| List | Flagged | Precision | Recall |")
    lines.append("|---|---|---|---|")
    lines.append(f"| Supervised alone at {alert_budget:.0%} | {sup_flagged} | {sup_p:.4f} | {sup_r:.4f} |")
    lines.append(f"| Union of supervised + anomaly (half each) | {union_flagged} | {union_p:.4f} | {union_r:.4f} |")
    lines.append("")
    if keep:
        lines.append(f"## Decision: keep the anomaly score")
        lines.append("")
        lines.append(f"Adding the anomaly score as a feature raised validation PR-AUC from {sup_auc:.4f} to {sup_anom_auc:.4f} (improvement {sup_anom_auc - sup_auc:.4f} > 0.01). The chosen model is updated to use the anomaly score.")
    else:
        if sup_anom_clf is None:
            reason = "the chosen model is not LightGBM, so the anomaly feature variant could not be fit"
        else:
            reason = f"PR-AUC moved from {sup_auc:.4f} to {sup_anom_auc:.4f} (change {sup_anom_auc - sup_auc:.4f}, not more than 0.01)"
        lines.append("## Decision: no measurable gain")
        lines.append("")
        lines.append(f"The anomaly score is not kept: {reason}, so there is no measurable gain. The chosen model is left unchanged.")
    lines.append("")
    with open("reports/anomaly.md", "w") as f:
        f.write("\n".join(lines))

    if keep:
        artifact["model"] = sup_anom_clf
        artifact["feature_columns"] = artifact["feature_columns"] + ["anomaly_score"]
        artifact["anomaly"] = {
            "model": iso,
            "preprocessor": pre,
            "feature": "anomaly_score",
            "numeric_features": numeric_features,
            "categorical_features": cat_features,
        }
        joblib.dump(artifact, "models/chosen_model.joblib")
        print("Updated models/chosen_model.joblib to use the anomaly score")
    else:
        print("Left models/chosen_model.joblib unchanged")

    print("Saved reports/anomaly.md")


if __name__ == "__main__":
    main()