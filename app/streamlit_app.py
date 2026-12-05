"""UPI Sentinel demo. Run from the project folder: streamlit run app/streamlit_app.py"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)  # the project code uses paths relative to the project folder

import pandas as pd
import streamlit as st

from src.load import load_config, load_data
from src.score import build_store, load_models, score

st.set_page_config(page_title="UPI Sentinel", layout="wide")

NEW_DEVICE = "A new device"
# wide report tables scroll sideways instead of being cut off
TABLE_CSS = "<style>[data-testid='stMarkdownContainer'] table {display: block; overflow-x: auto; font-size: 0.85rem;}</style>"


@st.cache_data(show_spinner="Loading data...")
def load_inputs():
    transactions, users, payees = load_data()
    return transactions, users, payees


@st.cache_data(show_spinner=False)
def test_rows():
    transactions = load_inputs()[0]
    start = pd.Timestamp(load_config()["valid_end"])
    return transactions[transactions["timestamp"] >= start].to_dict("records")


def reset_replay():
    """Each browser session gets its own store, because replay changes it."""
    transactions, users, payees = load_inputs()
    st.session_state.store = build_store(transactions, users, payees)
    st.session_state.position = 0
    st.session_state.log = []


def replay_one():
    txn = test_rows()[st.session_state.position]
    result = score(txn, st.session_state.store)  # score first
    st.session_state.store.update(txn)  # then remember it
    reasons = result["reasons"] + [""] * (3 - len(result["reasons"]))
    st.session_state.log.append(
        {
            "Time": txn["timestamp"],
            "Transaction": txn["txn_id"],
            "Payer": txn["payer_id"],
            "Receiver": txn["payee_id"],
            "Amount (Rs)": float(txn["amount"]),
            "Outcome": txn["status"],
            "Decision": result["decision"],
            "Probability": result["probability"],
            "Score": result["score"],
            "Reason 1": reasons[0],
            "Reason 2": reasons[1],
            "Reason 3": reasons[2],
        }
    )
    st.session_state.position += 1
    return result["decision"]


def replay(count, stop_at_alert=False):
    for _ in range(min(count, len(test_rows()) - st.session_state.position)):
        if replay_one() != "ALLOW" and stop_at_alert:
            break


def show_table(frame):
    st.dataframe(
        frame,
        hide_index=True,
        column_config={
            "Time": st.column_config.DatetimeColumn(format="DD MMM, HH:mm:ss"),
            "Amount (Rs)": st.column_config.NumberColumn(format="%.0f"),
            "Probability": st.column_config.NumberColumn(format="%.2f"),
            "Score": st.column_config.NumberColumn(format="%.4f"),
        },
    )


def replay_view(playing):
    if playing:
        replay(5)
    log = st.session_state.log
    total = len(test_rows())
    decisions = [row["Decision"] for row in log]
    columns = st.columns(4)
    columns[0].metric(f"Replayed (of {total:,})", f"{len(log):,}")
    columns[1].metric("Allowed", f"{decisions.count('ALLOW'):,}")
    columns[2].metric("Sent to review", f"{decisions.count('REVIEW'):,}")
    columns[3].metric("Blocked", f"{decisions.count('BLOCK'):,}")
    if not log:
        st.info("Nothing replayed yet. Step through payments or start auto-play.")
        return
    st.caption("Latest 25 payments, newest first")
    show_table(pd.DataFrame(log[-25:][::-1]).drop(columns=["Reason 2", "Reason 3", "Score"])
               .rename(columns={"Reason 1": "Top factor raising the score"}))


def replay_page():
    st.header("Replay")
    st.write("Test payments from May and June, in time order. Each one is scored using only earlier activity.")
    columns = st.columns(5)
    if columns[0].button("Next payment"):
        replay(1)
    if columns[1].button("Next 100"):
        with st.spinner("Scoring..."):
            replay(100)
    if columns[2].button("Run to next alert"):
        with st.spinner("Scoring..."):
            replay(2000, stop_at_alert=True)
    if columns[3].button("Start again"):
        reset_replay()
    playing = columns[4].toggle("Auto-play")
    st.fragment(replay_view, run_every=1.0 if playing else None)(playing)


def alerts_page():
    st.header("Alerts")
    alerts = pd.DataFrame([row for row in st.session_state.log if row["Decision"] != "ALLOW"])
    if alerts.empty:
        st.info("No alerts yet. Replay some payments first.")
        return
    columns = st.columns(3)
    chosen = columns[0].multiselect("Decision", ["BLOCK", "REVIEW"], default=["BLOCK", "REVIEW"])
    minimum = columns[1].number_input("Minimum amount (Rs)", min_value=0, value=0, step=500)
    search = columns[2].text_input("Payer, receiver or transaction ID").strip().upper()
    keep = alerts["Decision"].isin(chosen) & (alerts["Amount (Rs)"] >= minimum)
    if search:
        keep &= alerts[["Payer", "Receiver", "Transaction"]].apply(lambda c: c.str.contains(search, regex=False)).any(axis=1)
    shown = alerts[keep].iloc[::-1]
    st.write(f"{len(shown):,} of {len(alerts):,} alerts")
    if shown.empty:
        return
    show_table(shown.drop(columns=["Reason 1", "Reason 2", "Reason 3"]))
    txn_id = st.selectbox("Explain an alert", shown["Transaction"])
    row = shown[shown["Transaction"] == txn_id].iloc[0]
    st.subheader(f"{row['Decision']}: {row['Transaction']}")
    st.write("Factors that raised the score the most:")
    for column in ["Reason 1", "Reason 2", "Reason 3"]:
        if row[column]:
            st.markdown(f"- {row[column]}")


def latest_time():
    log = st.session_state.log
    return log[-1]["Time"] if log else pd.Timestamp(load_config()["valid_end"])


def payment_page():
    st.header("Try a payment")
    st.write("Score a made-up payment against the history replayed so far. It is not added to the history.")
    transactions, users, payees = load_inputs()
    store = st.session_state.store
    people = users.set_index("payer_id")
    receivers = payees.set_index("payee_id")

    left, right = st.columns(2)
    payer = left.selectbox("Payer", people.index)
    payee = right.selectbox(
        "Receiver",
        receivers.index,
        index=1,  # the first receiver is the same account as the first payer
        format_func=lambda p: f"{p} ({receivers.at[p, 'payee_type']})",
    )
    txn_type = "P2M" if receivers.at[payee, "payee_type"] == "merchant" else "P2P"
    amount = left.number_input("Amount (Rs)", min_value=1, max_value=100_000, value=500, step=100)
    modes = sorted(transactions.loc[transactions["txn_type"] == txn_type, "initiation_mode"].unique())
    mode = right.selectbox("How the payment is started", modes)
    devices = sorted(store.payer_devices.get(payer, set()))
    device = left.selectbox("Device", devices + [NEW_DEVICE], help="Devices this payer has already used, or a new one")
    cities = sorted(transactions["txn_city"].unique())
    city = right.selectbox("City", cities, index=cities.index(people.at[payer, "home_city"]), key=f"city_{payer}")
    network = left.selectbox("Network", sorted(transactions["network_type"].unique()))

    latest = latest_time()
    default = latest.ceil("min")
    day = right.date_input("Date", value=default.date(), min_value=latest.date())
    clock = right.time_input("Time", value=default.time(), step=60)
    st.caption(f"{txn_type} payment. Payer's home city: {people.at[payer, 'home_city']}. "
               f"Earliest allowed time: {latest:%d %b %Y, %H:%M:%S}.")

    if not st.button("Score this payment", type="primary"):
        return
    when = pd.Timestamp.combine(day, clock)
    if when < latest:
        st.error("Choose a time at or after the latest replayed payment.")
    elif payer == payee:
        st.error("The payer and receiver must be different accounts.")
    elif when < people.at[payer, "account_open_date"] or when < receivers.at[payee, "account_open_date"]:
        st.error("One of these accounts had not been opened at that time.")
    else:
        result = score(
            {
                "timestamp": when,
                "payer_id": payer,
                "payee_id": payee,
                "amount": float(amount),
                "txn_type": txn_type,
                "initiation_mode": mode,
                "network_type": network,
                "device_id": "NEW-DEVICE" if device == NEW_DEVICE else device,
                "txn_city": city,
            },
            store,
        )
        show = {"ALLOW": st.success, "REVIEW": st.warning, "BLOCK": st.error}[result["decision"]]
        show(f"Decision: {result['decision']}")
        decision = load_models()[1]
        columns = st.columns(2)
        columns[0].metric("Estimated fraud probability", f"{result['probability']:.0%}")
        columns[1].metric("Model score", f"{result['score']:.4f}")
        st.caption(f"The decision uses the model score: review above {decision['alert_threshold']:.4f}, "
                   f"block above {decision['block_threshold']:.4f}. The probability is for display only.")
        st.write("Factors that raised the score the most (listed even when the payment is allowed):")
        for reason in result["reasons"]:
            st.markdown(f"- {reason}")


def read_report(name):
    """Return {section title: markdown} for a report, '' being the introduction."""
    path = os.path.join("reports", name)
    if not os.path.exists(path):
        st.warning(f"{path} is missing.")
        return {}
    with open(path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    sections, title = {}, ""
    for line in text.splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
        elif not line.startswith("# "):
            sections[title] = sections.get(title, "") + line + "\n"
    return sections


def show_sections(sections, titles=None):
    for title in titles if titles is not None else sections:
        if title in sections:
            if title:
                st.subheader(title)
            st.markdown(sections[title])


def show_image(name, caption):
    path = os.path.join("reports", name)
    if os.path.exists(path):
        st.image(path, caption=caption, width=700)
    else:
        st.warning(f"{path} is missing.")


def performance_page():
    st.header("Performance")
    results, plots, choice, anomaly = st.tabs(["Test results", "Plots", "Model choice", "Anomaly detection"])
    with results:
        st.caption("May and June 2026. is_fraud = reported labels; true_is_fraud = simulator's ground truth.")
        show_sections(read_report("results.md"))
    with plots:
        show_image("pr_curve.png", "Precision and recall on the test period")
        show_image("recall_by_fraud_type.png", "Share of each fraud type that raised an alert, test period")
        show_image("shap_summary.png", "What moves the score (validation sample). Grey dots are text features.")
    with choice:
        st.caption("Compared on April (validation), not on the test period.")
        show_sections(read_report("model_comparison.md"))
        st.subheader("Adding feature groups one at a time")
        show_sections(read_report("ablation.md"))
    with anomaly:
        show_sections(read_report("anomaly.md"))


def receivers_page():
    st.header("Receivers")
    st.write("Groups of person receivers found by clustering payments before April. "
             "Analysis only: the groups are not used to score payments.")
    sections = read_report("clusters.md")
    main = ["Cluster profile (medians)", "Verdict", "Baseline: top payees by peak_24h", "Coverage"]
    main += [t for t in sections if t.startswith("Sensitivity")] + ["Limitations"]
    show_sections(sections, main)
    with st.expander("Method and full cluster tables"):
        show_sections(sections, [t for t in sections if t not in main])


PAGES = {
    "Replay": replay_page,
    "Alerts": alerts_page,
    "Try a payment": payment_page,
    "Performance": performance_page,
    "Receivers": receivers_page,
}

st.markdown(TABLE_CSS, unsafe_allow_html=True)
st.sidebar.title("UPI Sentinel")
page = st.sidebar.radio("Page", list(PAGES))
st.warning("Synthetic data, demonstration only")

try:
    load_models()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

if "store" not in st.session_state:
    with st.spinner("Building payment history..."):
        reset_replay()

PAGES[page]()