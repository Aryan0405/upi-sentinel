import argparse
import json
import os
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

try:
    from src.load import load_config
    from src.train import CATEGORICAL_FEATURES, load_split, prepare_lgbm_frame, rules_score
    import src.explain as explain_mod
except ImportError:
    from load import load_config
    from train import CATEGORICAL_FEATURES, load_split, prepare_lgbm_frame, rules_score
    import explain as explain_mod

warnings.filterwarnings("ignore")

SEED = load_config()["seed"]


def load_chosen():
    return joblib.load("models/chosen_model.joblib")


def score_frame(artifact, df, feature_columns):
    if artifact["name"] == "lightgbm":
        X = prepare_lgbm_frame(df, artifact["feature_columns"], artifact["category_levels"])
        return artifact["model"].predict_proba(X)[:, 1]
    return artifact["model"].predict_proba(df[feature_columns])[:, 1]


def load_rows(mode):
    config = load_config()
    train_end = pd.Timestamp(config["train_end"])
    valid_end = pd.Timestamp(config["valid_end"])
    features = pd.read_parquet("data/features.parquet")
    transactions = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    df = features.merge(transactions[["txn_id", "timestamp", "is_fraud", "txn_city"]], on="txn_id", how="left")
    df = df.sort_values(["timestamp", "txn_id"]).reset_index(drop=True)
    if mode == "final":
        sub = df[df["timestamp"] >= valid_end].reset_index(drop=True)
    else:
        sub = df[(df["timestamp"] >= train_end) & (df["timestamp"] < valid_end)].reset_index(drop=True)
    # ground truth
    gt = pd.read_csv("data/ground_truth.csv")
    sub = sub.merge(gt[["txn_id", "episode_id", "true_is_fraud", "fraud_type"]], on="txn_id", how="left")
    return sub, config


def thresholds_from_scores(scores, block_budget, alert_budget):
    block_q = float(np.quantile(scores, 1 - block_budget))
    alert_q = float(np.quantile(scores, 1 - alert_budget))
    return block_q, alert_q


def assign_tier(scores, block_q, alert_q):
    return np.where(scores > block_q, "BLOCK", np.where(scores > alert_q, "REVIEW", "ALLOW"))


def pr_auc(y, s):
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, s))


def rupee_recall(y, tier_mask, amount):
    fraud_amount = amount[y == 1].sum()
    flagged_fraud_amount = amount[(y == 1) & tier_mask].sum()
    if fraud_amount == 0:
        return float("nan")
    return float(flagged_fraud_amount / fraud_amount)


def tier_metrics(y, tiers, amount, tier_name):
    if tier_name == "BLOCK":
        mask = tiers == "BLOCK"
    elif tier_name == "REVIEW":
        mask = tiers == "REVIEW"
    else:
        mask = (tiers == "BLOCK") | (tiers == "REVIEW")
    flagged = int(mask.sum())
    tp = int(((y == 1) & mask).sum())
    precision = tp / flagged if flagged else 0.0
    recall = tp / int((y == 1).sum()) if int((y == 1).sum()) else 0.0
    rr = rupee_recall(y, mask, amount)
    share = flagged / len(y)
    return {"tier": tier_name, "flagged": flagged, "precision": precision, "recall": recall, "rupee_recall": rr, "flagged_share": share}


def bootstrap_ci(y, scores, tiers, amount, episode, seed, n=500):
    rng = np.random.default_rng(seed)
    has_ep = episode.notna().to_numpy()
    grouped = {}
    for ep in episode[has_ep].unique():
        grouped[ep] = np.where(episode.to_numpy() == ep)[0]
    single_idx = np.where(~has_ep)[0]

    def resample():
        idx = []
        keys = list(grouped.keys())
        if keys:
            chosen = rng.choice(keys, size=len(keys), replace=True)
            for g in chosen:
                idx.extend(grouped[g].tolist())
        if len(single_idx) > 0:
            chosen_s = rng.choice(single_idx, size=len(single_idx), replace=True)
            idx.extend(chosen_s.tolist())
        return np.array(idx)

    prs = []
    acc = {"BLOCK": {"prec": [], "rec": [], "rr": []},
           "REVIEW": {"prec": [], "rec": [], "rr": []},
           "BLOCK+REVIEW": {"prec": [], "rec": [], "rr": []}}

    def tier_mask(t, name):
        if name == "BLOCK":
            return t == "BLOCK"
        if name == "REVIEW":
            return t == "REVIEW"
        return (t == "BLOCK") | (t == "REVIEW")

    for _ in range(n):
        idx = resample()
        if len(np.unique(y[idx])) < 2:
            continue
        prs.append(average_precision_score(y[idx], scores[idx]))
        t = tiers[idx]
        yy = y[idx]
        aa = amount[idx]
        for name in ["BLOCK", "REVIEW", "BLOCK+REVIEW"]:
            mmask = tier_mask(t, name)
            tp = int(((yy == 1) & mmask).sum())
            flagged = int(mmask.sum())
            prec = tp / flagged if flagged else 0.0
            rec = tp / int((yy == 1).sum()) if int((yy == 1).sum()) else 0.0
            fa = aa[(yy == 1) & mmask].sum()
            tot = aa[yy == 1].sum()
            rr = float(fa / tot) if tot else float("nan")
            acc[name]["prec"].append(prec)
            acc[name]["rec"].append(rec)
            acc[name]["rr"].append(rr)

    def ci(arr):
        arr = [a for a in arr if not (isinstance(a, float) and np.isnan(a))]
        if not arr:
            return (float("nan"), float("nan"))
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    out = {"pr_auc": ci(prs)}
    for name in ["BLOCK", "REVIEW", "BLOCK+REVIEW"]:
        out[name] = {
            "precision": ci(acc[name]["prec"]),
            "recall": ci(acc[name]["rec"]),
            "rupee_recall": ci(acc[name]["rr"]),
        }
    return out


def evaluate(mode, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    config = load_config()
    artifact = load_chosen()
    train, valid, feature_columns = load_split()

    # assert validation PR-AUC
    val_scores = score_frame(artifact, valid, feature_columns)
    val_auc = pr_auc(valid["is_fraud"].to_numpy(), val_scores)
    assert round(val_auc, 4) == 0.7482, f"Validation PR-AUC {val_auc} != 0.7482"

    if mode == "final":
        if not (os.path.exists("models/decision.json") and os.path.exists("models/calibrator.joblib")):
            print("Refusing to run --final: models/decision.json or models/calibrator.joblib missing.")
            return
        with open("models/decision.json") as f:
            dec = json.load(f)
        block_q = dec["block_threshold"]
        alert_q = dec["alert_threshold"]
        iso = joblib.load("models/calibrator.joblib")
    else:
        block_budget = config["block_budget"]
        alert_budget = config["alert_budget"]
        block_q, alert_q = thresholds_from_scores(val_scores, block_budget, alert_budget)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(val_scores, valid["is_fraud"].to_numpy())
        decision = {"block_threshold": block_q, "alert_threshold": alert_q, "block_budget": block_budget, "alert_budget": alert_budget}
        with open("models/decision.json", "w") as f:
            json.dump(decision, f, indent=2)
        joblib.dump(iso, "models/calibrator.joblib")

    df, cfg = load_rows(mode)
    amount = df["amount"].to_numpy()
    scores = score_frame(artifact, df, feature_columns)
    tiers = assign_tier(scores, block_q, alert_q)
    calibrated = iso.predict(scores)

    # rules baseline PR-AUC
    rules_scores = rules_score(df).to_numpy() if hasattr(rules_score(df), "to_numpy") else np.asarray(rules_score(df))
    rules_auc_obs = pr_auc(df["is_fraud"].to_numpy(), rules_scores)
    rules_auc_true = pr_auc(df["true_is_fraud"].to_numpy(), rules_scores)

    # SHAP summary plot + alerts.csv via explain
    rng = np.random.default_rng(SEED)
    sample_idx = rng.choice(len(valid), size=min(500, len(valid)), replace=False)
    sample = valid.iloc[sample_idx].reset_index(drop=True)
    fig = explain_mod.shap_summary_plot(sample)
    fig.savefig(os.path.join(out_dir, "shap_summary.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)
    explain_mod.write_alerts_csv(df, scores, calibrated, tiers, out_dir)

    # PR curve plot
    plt.figure()
    for label_col, color in [("is_fraud", "C0"), ("true_is_fraud", "C1")]:
        y = df[label_col].to_numpy()
        prec, rec, _ = precision_recall_curve(y, scores)
        plt.plot(rec, prec, label=label_col)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curve.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # tier by label count table
    tier_counts = {}
    for label_col in ["is_fraud", "true_is_fraud"]:
        y = df[label_col].to_numpy()
        tc = {}
        for t in ["ALLOW", "REVIEW", "BLOCK"]:
            tc[t] = int(((tiers == t) & (y == 1)).sum())
        tier_counts[label_col] = tc

    # recall by fraud type (true only)
    recall_by_type = {}
    for ft in sorted(df.loc[df["true_is_fraud"] == 1, "fraud_type"].unique()):
        mask_ft = (df["fraud_type"] == ft).to_numpy()
        caught = int((((tiers == "BLOCK") | (tiers == "REVIEW")) & mask_ft & (df["true_is_fraud"].to_numpy() == 1)).sum())
        total = int((mask_ft & (df["true_is_fraud"].to_numpy() == 1)).sum())
        recall_by_type[ft] = {"fraud_count": total, "caught": caught, "recall": (caught / total if total else float("nan"))}

    # fraud type plot
    plt.figure()
    names = list(recall_by_type.keys())
    vals = [recall_by_type[n]["recall"] for n in names]
    plt.bar(names, vals)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Recall")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "recall_by_fraud_type.png"), dpi=120, bbox_inches="tight")
    plt.close()

    # per month
    months = sorted(df["timestamp"].dt.to_period("M").astype(str).unique())
    per_month = {}
    for m in months:
        mmask = df["timestamp"].dt.to_period("M").astype(str).to_numpy() == m
        pm = {}
        for label_col in ["is_fraud", "true_is_fraud"]:
            y = df[label_col].to_numpy()[mmask]
            s = scores[mmask]
            t = tiers[mmask]
            flagged_mask = (t == "BLOCK") | (t == "REVIEW")
            tp = int(((y == 1) & flagged_mask).sum())
            flagged = int(flagged_mask.sum())
            pm[label_col] = {
                "rows": int(mmask.sum()),
                "fraud_count": int((y == 1).sum()),
                "pr_auc": pr_auc(y, s),
                "precision": (tp / flagged if flagged else 0.0),
                "recall": (tp / int((y == 1).sum()) if int((y == 1).sum()) else 0.0),
                "flagged_share": (flagged / int(mmask.sum()) if int(mmask.sum()) else 0.0),
            }
        per_month[m] = pm

    # false alarm by age_group and city for both labels
    def fa_table(group_col):
        out = {}
        for g, sub in df.groupby(group_col):
            idx = sub.index.to_numpy()
            t = tiers[idx]
            flagged = (t == "BLOCK") | (t == "REVIEW")
            res = {}
            for label_col in ["is_fraud", "true_is_fraud"]:
                y = df[label_col].to_numpy()[idx]
                fa = int((flagged & (y == 0)).sum())
                genuine = int((y == 0).sum())
                res[label_col] = {"rows": int(len(idx)), "genuine": genuine, "false_alarms": fa, "rate": (fa / genuine if genuine else float("nan"))}
            out[g] = res
        return out

    fa_age = fa_table("age_group")
    fa_city = fa_table("txn_city")

    # bootstrap CI
    episode = df["episode_id"]
    ci = {}
    for label_col in ["is_fraud", "true_is_fraud"]:
        y = df[label_col].to_numpy()
        ci[label_col] = bootstrap_ci(y, scores, tiers, amount, episode, SEED, n=500)

    # tier metrics for both labels
    tier_metrics_all = {}
    for label_col in ["is_fraud", "true_is_fraud"]:
        y = df[label_col].to_numpy()
        tier_metrics_all[label_col] = {}
        for t in ["BLOCK", "REVIEW", "BLOCK+REVIEW"]:
            tier_metrics_all[label_col][t] = tier_metrics(y, tiers, amount, t)

    # write report
    is_final = mode == "final"
    report_name = "results.md" if is_final else "dryrun.md"
    report_path = os.path.join(out_dir, report_name)
    lines = []
    lines.append("# Evaluation" + (" (final)" if is_final else " (dry run on validation)"))
    lines.append("")
    lines.append("April (validation split) was used for early stopping, model selection, thresholds and calibration.")
    lines.append("")
    lines.append("Rupee-weighted recall = flagged fraud amount / total fraud amount, all statuses.")
    lines.append("")
    lines.append(f"Thresholds on raw scores: BLOCK above {block_q:.6f}, REVIEW above {alert_q:.6f}. False alarm rate = flagged genuine rows / all genuine rows (BLOCK+REVIEW).")
    lines.append("")
    lines.append("## PR-AUC")
    lines.append("")
    lines.append("| Label | PR-AUC | 95% CI |")
    lines.append("|---|---|---|")
    for label_col in ["is_fraud", "true_is_fraud"]:
        lo, hi = ci[label_col]["pr_auc"]
        lines.append(f"| {label_col} | {pr_auc(df[label_col].to_numpy(), scores):.4f} | [{lo:.4f}, {hi:.4f}] |")
    lines.append("")
    lines.append(f"Rules baseline PR-AUC: is_fraud={rules_auc_obs:.4f}, true_is_fraud={rules_auc_true:.4f}")
    lines.append("")
    for label_col in ["is_fraud", "true_is_fraud"]:
        lines.append(f"## {label_col}: tier metrics")
        lines.append("")
        lines.append("| Tier | Flagged | Precision | Recall | Rupee-weighted recall | Flagged share | 95% CI (precision) | 95% CI (recall) | 95% CI (rupee recall) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for t in ["BLOCK", "REVIEW", "BLOCK+REVIEW"]:
            m = tier_metrics_all[label_col][t]
            c = ci[label_col][t]
            lo_p, hi_p = c["precision"]
            lo_r, hi_r = c["recall"]
            lo_rr, hi_rr = c["rupee_recall"]
            lines.append(
                f"| {t} | {m['flagged']} | {m['precision']:.4f} | {m['recall']:.4f} | {m['rupee_recall']:.4f} | {m['flagged_share']:.4f} | [{lo_p:.4f},{hi_p:.4f}] | [{lo_r:.4f},{hi_r:.4f}] | [{lo_rr:.4f},{hi_rr:.4f}] |"
            )
        lines.append("")
    lines.append("## Tier by label count (ALLOW, REVIEW, BLOCK)")
    lines.append("")
    lines.append("| Label | Label value | ALLOW | REVIEW | BLOCK |")
    lines.append("|---|---|---|---|---|")
    for label_col in ["is_fraud", "true_is_fraud"]:
        y = df[label_col].to_numpy()
        for lv in [0, 1]:
            counts = {t: int(((tiers == t) & (y == lv)).sum()) for t in ["ALLOW", "REVIEW", "BLOCK"]}
            lines.append(f"| {label_col} | {lv} | {counts['ALLOW']} | {counts['REVIEW']} | {counts['BLOCK']} |")
    lines.append("")
    lines.append("## Recall by fraud type (true_is_fraud only)")
    lines.append("")
    lines.append("| Fraud type | Fraud count | Caught | Recall |")
    lines.append("|---|---|---|---|")
    for ft, v in recall_by_type.items():
        lines.append(f"| {ft} | {v['fraud_count']} | {v['caught']} | {v['recall']:.4f} |")
    lines.append("")
    lines.append("## Results per month")
    lines.append("")
    lines.append("| Month | Label | Rows | Fraud count | PR-AUC | Precision (B+R) | Recall (B+R) | Flagged share (B+R) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for m in months:
        for label_col in ["is_fraud", "true_is_fraud"]:
            pm = per_month[m][label_col]
            lines.append(f"| {m} | {label_col} | {pm['rows']} | {pm['fraud_count']} | {pm['pr_auc']:.4f} | {pm['precision']:.4f} | {pm['recall']:.4f} | {pm['flagged_share']:.4f} |")
    lines.append("")
    lines.append("## False alarm rate by age group")
    lines.append("")
    for label_col in ["is_fraud", "true_is_fraud"]:
        lines.append(f"### {label_col}")
        lines.append("")
        lines.append("| Age group | Rows | Genuine rows | False alarms | False alarm rate |")
        lines.append("|---|---|---|---|---|")
        for ag, v in fa_age.items():
            lines.append(f"| {ag} | {v[label_col]['rows']} | {v[label_col]['genuine']} | {v[label_col]['false_alarms']} | {v[label_col]['rate']:.4f} |")
        lines.append("")
    lines.append("## False alarm rate by transaction city")
    lines.append("")
    for label_col in ["is_fraud", "true_is_fraud"]:
        lines.append(f"### {label_col}")
        lines.append("")
        lines.append("| City | Rows | Genuine rows | False alarms | False alarm rate |")
        lines.append("|---|---|---|---|---|")
        for city, v in fa_city.items():
            lines.append(f"| {city} | {v[label_col]['rows']} | {v[label_col]['genuine']} | {v[label_col]['false_alarms']} | {v[label_col]['rate']:.4f} |")
        lines.append("")
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {report_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    mode = "final" if args.final else "dry"
    if args.final and os.path.exists("reports/results.md"):
        print("Refusing to run --final: reports/results.md already exists.")
        return
    out_dir = "reports" if args.final else "reports/dryrun"
    evaluate(mode, out_dir)


if __name__ == "__main__":
    main()