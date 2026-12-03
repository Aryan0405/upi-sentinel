import os
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    from src.load import load_config
except ImportError:
    from load import load_config

warnings.filterwarnings("ignore")

NS_PER_HOUR = 3600 * 1_000_000_000
NS_PER_DAY = 86400 * 1_000_000_000


def load_pre_train():
    config = load_config()
    train_end = pd.Timestamp(config["train_end"])
    tx = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    tx = tx[tx["timestamp"] < train_end].sort_values(["timestamp", "txn_id"]).reset_index(drop=True)
    users = pd.read_csv("data/users.csv", parse_dates=["account_open_date"])
    payees = pd.read_csv("data/payees.csv", parse_dates=["account_open_date"])
    return tx, users, payees, train_end


def build_receiver_features(tx, payees, train_end):
    success = tx[tx["status"] == "SUCCESS"]
    receipts_by_payee = {p: g for p, g in success.groupby("payee_id")}
    outgoing_by_payer = {
        p: g["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        for p, g in tx.groupby("payer_id")
    }

    person_ids = set(payees.loc[payees["payee_type"] == "person", "payee_id"])
    payee_open = payees.set_index("payee_id")["account_open_date"]

    rows = []
    for payee, g in receipts_by_payee.items():
        if payee not in person_ids or len(g) < 3:
            continue

        times = g["timestamp"].to_numpy().astype("datetime64[ns]").astype(np.int64)
        amounts = g["amount"].to_numpy()
        n = len(times)

        peak = 0
        left = 0
        for right in range(n):
            while times[right] - times[left] > NS_PER_DAY:
                left += 1
            peak = max(peak, right - left + 1)

        out = outgoing_by_payer.get(payee)
        if out is not None and len(out) > 0:
            followed = 0
            for t in times:
                idx = int(np.searchsorted(out, t, side="right"))
                if idx < len(out) and out[idx] <= t + NS_PER_HOUR:
                    followed += 1
            follow_share = followed / n
        else:
            follow_share = 0.0

        rows.append(
            {
                "payee_id": payee,
                "receipts": n,
                "unique_payers": int(g["payer_id"].nunique()),
                "new_payer_share": g["payer_id"].nunique() / n,
                "median_amount": float(np.median(amounts)),
                "peak_24h": int(peak),
                "account_age_days": int((train_end - payee_open.loc[payee]).days),
                "follow_share": float(follow_share),
            }
        )

    return pd.DataFrame(rows).reset_index(drop=True)


def mean_pairwise_ari(labelings):
    pairs = []
    for i in range(len(labelings)):
        for j in range(i + 1, len(labelings)):
            pairs.append(adjusted_rand_score(labelings[i], labelings[j]))
    return float(np.mean(pairs))


def choose_k(X, seed):
    seeds = [seed + i for i in range(10)]
    records = []
    for k in range(2, 9):
        base = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        sil = float(silhouette_score(X, base.labels_))
        labelings = [KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X) for s in seeds]
        stab = mean_pairwise_ari(labelings)
        records.append({"k": k, "silhouette": sil, "stability": stab})

    best = sorted(records, key=lambda r: (-r["silhouette"], -r["stability"]))[0]
    return best["k"], records


def fraud_receivers_before(tx, train_end):
    gt = pd.read_csv("data/ground_truth.csv")
    pre = tx[["txn_id", "payee_id"]].merge(gt, on="txn_id", how="left")
    fraud = pre[pre["true_is_fraud"] == 1]
    return set(fraud["payee_id"].unique())


def cluster_table(labels, features, fraud_set):
    base_share = np.mean([p in fraud_set for p in features["payee_id"]])
    total_fraud = len(fraud_set)
    df = features.copy()
    df["cluster"] = labels
    rows = []
    for c in sorted(df["cluster"].unique()):
        sub = df[df["cluster"] == c]
        size = len(sub)
        fraud_count = int(sum(p in fraud_set for p in sub["payee_id"]))
        share = fraud_count / size if size else 0.0
        lift = share / base_share if base_share > 0 else float("nan")
        frac_all = fraud_count / total_fraud if total_fraud else 0.0
        rows.append(
            {
                "cluster": int(c),
                "size": size,
                "fraud_receivers": fraud_count,
                "share": share,
                "lift": lift,
                "frac_all_fraud": frac_all,
            }
        )
    return rows, base_share, total_fraud


def fmt_table(rows, include_noise_label=False):
    lines = ["| Cluster | Size | Fraud receivers | Share of fraud receivers | Lift over base | Share of all fraud receivers |", "|---|---|---|---|---|---|"]
    for r in rows:
        name = "noise" if (include_noise_label and r["cluster"] == -1) else str(r["cluster"])
        lines.append(
            f"| {name} | {r['size']} | {r['fraud_receivers']} | {r['share']:.4f} | {r['lift']:.2f} | {r['frac_all_fraud']:.4f} |"
        )
    return lines


def main():
    os.makedirs("reports", exist_ok=True)
    seed = load_config()["seed"]

    tx, users, payees, train_end = load_pre_train()
    features = build_receiver_features(tx, payees, train_end)
    print(f"Person payees with >=3 receipts before train_end: {len(features)}")

    feature_cols = [
        "receipts",
        "unique_payers",
        "new_payer_share",
        "median_amount",
        "peak_24h",
        "account_age_days",
        "follow_share",
    ]
    X = StandardScaler().fit_transform(features[feature_cols].to_numpy())

    best_k, k_records = choose_k(X, seed)
    print(f"Chosen k={best_k} (silhouette + stability, before ground truth)")
    for r in k_records:
        print(f"  k={r['k']} silhouette={r['silhouette']:.4f} stability={r['stability']:.4f}")

    km = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit(X)
    km_labels = km.labels_
    km_stability = next(r["stability"] for r in k_records if r["k"] == best_k)

    hdb = HDBSCAN(min_cluster_size=10).fit(X)
    hdb_labels = hdb.labels_

    fraud_set = fraud_receivers_before(tx, train_end)
    print(f"Fraud receivers before train_end: {len(fraud_set)}")

    km_rows, base_share, total_fraud = cluster_table(km_labels, features, fraud_set)
    hdb_rows, _, _ = cluster_table(hdb_labels, features, fraud_set)

    max_lift = max(r["lift"] for r in km_rows if not np.isnan(r["lift"]))
    useful = (km_stability >= 0.8) and (max_lift >= 3.0)

    lines = ["# Receiver clusters", ""]
    lines.append(f"Person payees with at least 3 successful receipts before train_end ({train_end.date()}); features built only from transactions before train_end. Features standardised before clustering. Ground truth was loaded only after k and settings were chosen. A fraud receiver is a payee with at least one transaction before train_end whose true_is_fraud = 1 (regardless of transaction status), per ground_truth.csv.")
    lines.append("")
    lines.append("## Model selection (silhouette + stability, no ground truth)")
    lines.append("")
    lines.append("K-Means with n_init=10. Stability = mean pairwise adjusted Rand index over 10 seeds.")
    lines.append("")
    lines.append("| k | Silhouette | Stability (mean pairwise ARI) |")
    lines.append("|---|---|---|")
    for r in k_records:
        marker = " (chosen)" if r["k"] == best_k else ""
        lines.append(f"| {r['k']}{marker} | {r['silhouette']:.4f} | {r['stability']:.4f} |")
    lines.append("")
    lines.append(f"Chosen k = {best_k} (highest silhouette, tie-break on stability). HDBSCAN settings: min_cluster_size=10.")
    lines.append("")
    lines.append(f"Base share of fraud receivers = {base_share:.4f} ({sum(p in fraud_set for p in features['payee_id'])} of {len(features)} clustered payees). Total fraud receivers before train_end = {total_fraud}.")
    lines.append("")
    lines.append(f"## K-Means (k={best_k})")
    lines.append("")
    lines.extend(fmt_table(km_rows))
    lines.append("")
    lines.append("Note: \"Share of all fraud receivers\" is computed over all fraud receivers before train_end, including unclustered ones.")
    lines.append("")
    lines.append("## HDBSCAN")
    lines.append("")
    lines.extend(fmt_table(hdb_rows, include_noise_label=True))
    lines.append("")
    lines.append("Note: \"Share of all fraud receivers\" is computed over all fraud receivers before train_end, including unclustered ones.")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    if useful:
        lines.append(f"Useful: stability {km_stability:.4f} >= 0.8 and a cluster has lift {max_lift:.2f} >= 3x the base share of fraud receivers.")
    else:
        reasons = []
        if km_stability < 0.8:
            reasons.append(f"stability {km_stability:.4f} < 0.8")
        if max_lift < 3.0:
            reasons.append(f"best lift {max_lift:.2f} < 3x base share")
        lines.append("Not useful: " + "; ".join(reasons) + ". Clustering is analysis only and is not a model input.")
    lines.append("")

    outgoing_payers = set(tx["payer_id"].unique())

    feat = features.copy()
    feat["cluster"] = km_labels
    lines.append("## Cluster profile (medians)")
    lines.append("")
    header = "| Cluster | " + " | ".join(feature_cols) + " | Payees with outgoing history |"
    sep = "|" + "---|" * (len(feature_cols) + 2)
    lines.append(header)
    lines.append(sep)
    for c in sorted(feat["cluster"].unique()):
        sub = feat[feat["cluster"] == c]
        meds = [f"{sub[col].median():.2f}" for col in feature_cols]
        out_cnt = int(sum(p in outgoing_payers for p in sub["payee_id"]))
        lines.append(f"| {c} | " + " | ".join(meds) + f" | {out_cnt} |")
    lines.append("")
    small = min(km_rows, key=lambda r: r["size"])
    n_small = small["size"]
    baseline = features.sort_values(
        ["peak_24h", "receipts", "payee_id"], ascending=[False, False, True]
    ).head(n_small)
    baseline_fraud = int(sum(p in fraud_set for p in baseline["payee_id"]))

    cutoff = int(baseline.iloc[-1]["peak_24h"])
    above = features[features["peak_24h"] > cutoff]
    tied = features[features["peak_24h"] == cutoff]
    above_fraud = int(sum(p in fraud_set for p in above["payee_id"]))
    tied_fraud = int(sum(p in fraud_set for p in tied["payee_id"]))
    if len(tied) > 0:
        expected_random = above_fraud + (n_small - len(above)) * (tied_fraud / len(tied))
    else:
        expected_random = above_fraud

    lines.append("## Baseline: top payees by peak_24h")
    lines.append("")
    lines.append(f"Small K-Means cluster is cluster {small['cluster']} with {n_small} payees. Taking the top {n_small} payees by peak_24h (ties broken by receipts, then payee_id):")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Payees examined | {n_small} |")
    lines.append(f"| Fraud receivers in baseline | {baseline_fraud} |")
    lines.append(f"| Baseline fraud share | {baseline_fraud / n_small:.4f} |")
    lines.append(f"| peak_24h cutoff value | {cutoff} |")
    lines.append(f"| Payees with peak_24h above cutoff | {len(above)} (fraud: {above_fraud}) |")
    lines.append(f"| Payees tied at cutoff | {len(tied)} (fraud: {tied_fraud}) |")
    lines.append(f"| Expected fraud under random tie-breaking | {expected_random:.2f} |")
    lines.append("")

    clustered_fraud = int(sum(p in fraud_set for p in features["payee_id"]))
    merchant_ids = set(payees.loc[payees["payee_type"] != "person", "payee_id"])
    merchant_fraud = sum(1 for p in fraud_set if p in merchant_ids)
    excluded_person_few = (len(fraud_set) - merchant_fraud) - clustered_fraud

    captured_small = small["fraud_receivers"]

    lines.append("## Coverage")
    lines.append("")
    lines.append("| Group | Count |")
    lines.append("|---|---|")
    lines.append(f"| All fraud receivers before train_end | {len(fraud_set)} |")
    lines.append(f"| Excluded because merchant | {merchant_fraud} |")
    lines.append(f"| Excluded because person with fewer than 3 successful receipts | {excluded_person_few} |")
    lines.append(f"| Eligible (clustered) | {clustered_fraud} |")
    lines.append(f"| Captured by the small K-Means cluster | {captured_small} ({captured_small / clustered_fraud:.4f} of eligible; {captured_small / len(fraud_set):.4f} of all) |")
    lines.append("")

    sens_cols = feature_cols
    sens_df = features[sens_cols].copy()
    for c in ["receipts", "unique_payers", "median_amount", "peak_24h", "account_age_days"]:
        sens_df[c] = np.log1p(sens_df[c])
    X_sens = StandardScaler().fit_transform(sens_df.to_numpy())
    km_sens = KMeans(n_clusters=2, n_init=10, random_state=seed).fit(X_sens)
    sens_sil = float(silhouette_score(X_sens, km_sens.labels_))
    sens_sizes = pd.Series(km_sens.labels_).value_counts()
    sens_small_label = int(sens_sizes.idxmin())
    sens_small_mask = km_sens.labels_ == sens_small_label
    sens_small_size = int(sens_small_mask.sum())
    sens_small_fraud = int(sum(p in fraud_set for p in features.loc[sens_small_mask, "payee_id"]))

    lines.append("## Sensitivity (all 7 features; log1p on receipts, unique_payers, median_amount, peak_24h, account_age_days; new_payer_share and follow_share untransformed)")
    lines.append("")
    lines.append("Reported only; not used for selection.")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Silhouette | {sens_sil:.4f} |")
    lines.append(f"| Small cluster size | {sens_small_size} |")
    lines.append(f"| Fraud receivers in small cluster | {sens_small_fraud} |")
    lines.append("")

    lines.append("## Limitations")
    lines.append("")
    lines.append("- Features use pre-April data only (transactions before train_end); later months are not tested here.")
    lines.append("- HDBSCAN does not isolate the same group as the small K-Means cluster, so the separation is method dependent.")
    lines.append("- follow_share is 0 where outgoing payments are not observable (payees with no outgoing history in the log); outgoing attempts of any status are counted, while receipts are successful only.")
    lines.append("- The separation reflects the simulator's design rules, not real-world fraud receiver behaviour.")
    lines.append("- The log1p check changed the groups; see the Sensitivity section.")
    lines.append("- Seed stability is not robustness: it measures reproducibility, not whether the grouping holds on new data.")
    out_counts = [f"cluster {c}: {int(sum(p in outgoing_payers for p in feat[feat['cluster'] == c]['payee_id']))} of {len(feat[feat['cluster'] == c])}" for c in sorted(feat["cluster"].unique())]
    lines.append("- Payees with outgoing history per cluster: " + "; ".join(out_counts) + ".")
    lines.append("")
    with open("reports/clusters.md", "w") as f:
        f.write("\n".join(lines))

    print(f"Stability(k={best_k})={km_stability:.4f}  max lift={max_lift:.2f}  useful={useful}")
    print(f"Baseline top {n_small} by peak_24h: {baseline_fraud} fraud receivers")
    print("Saved reports/clusters.md")


if __name__ == "__main__":
    main()