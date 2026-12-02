"""UPI Sentinel synthetic data generator. Deterministic for a given SEED.
Run: python generate_data.py   ->  data/{transactions,users,payees,ground_truth}.csv
All entities are fictional."""
from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 100_000
N_USERS = 3000
N_EXTERNAL = 5000          # people who only receive money
N_MERCHANTS = 1800
N_MULES = 140
N_FAKE_MERCHANTS = 25
START = pd.Timestamp("2026-01-01")
DAYS = 181                 # 1 Jan to 30 Jun 2026
LIMIT = 100_000            # simplified per-txn and per-day outgoing cap
rng = np.random.default_rng(SEED)

CITIES = {  # name: (lat, lon, weight)
    "Mumbai": (19.076, 72.878, .16), "Delhi": (28.614, 77.209, .14), "Bengaluru": (12.972, 77.595, .13),
    "Pune": (18.520, 73.857, .09), "Hyderabad": (17.385, 78.487, .09), "Chennai": (13.083, 80.271, .08),
    "Kolkata": (22.573, 88.364, .07), "Ahmedabad": (23.023, 72.571, .06), "Jaipur": (26.912, 75.787, .05),
    "Lucknow": (26.847, 80.947, .05), "Indore": (22.720, 75.858, .04), "Patna": (25.594, 85.138, .04)}
CNAMES = list(CITIES)
CW = np.array([v[2] for v in CITIES.values()]); CW /= CW.sum()
BANKS = ["SBI", "HDFC", "ICICI", "Axis", "Kotak", "PNB", "BoB", "Canara", "Union", "IDFC"]
BW = [.27, .17, .14, .10, .07, .07, .06, .05, .04, .03]
APPS = ["PhonePe", "GPay", "Paytm", "BHIM", "Other"]
AW = [.46, .34, .09, .03, .08]
# category: (share, median amount, sigma, open_hour, close_hour)
MCC = {"grocery": (.28, 220, .9, 7, 22), "food": (.22, 180, .8, 8, 24), "transport": (.12, 90, .8, 5, 24),
       "fuel": (.06, 500, .6, 6, 23), "pharmacy": (.06, 260, .9, 8, 23), "shopping": (.10, 650, 1.1, 10, 22),
       "utilities": (.07, 800, .8, 7, 23), "recharge": (.04, 299, .4, 0, 24), "entertainment": (.03, 400, .8, 9, 24),
       "education": (.01, 6000, 1.0, 9, 19), "travel": (.01, 2500, 1.0, 0, 24)}
HOUR_W = np.array([.8, .4, .25, .2, .25, .6, 1.6, 3, 4.6, 5.6, 6.2, 6.4, 6.4, 6, 5.4, 5.4, 5.8, 6.8, 7.6, 8, 7.4, 5.8, 3.6, 1.8])
HOUR_W /= HOUR_W.sum()

def pick(seq, p=None):
    return seq[rng.choice(len(seq), p=p)]

def hexid(prefix):
    return prefix + format(int(rng.integers(16**7, 16**8)), "x")

def rand_time(day=None, night_bias=0.0):
    day = int(rng.integers(DAYS)) if day is None else day
    hour = int(rng.choice([22, 23, 0, 1, 2, 3, 4])) if rng.random() < night_bias else int(rng.choice(24, p=HOUR_W))
    return START + pd.Timedelta(days=day, hours=hour, seconds=int(rng.integers(3600)))

# ---------------- entities ----------------
n_people = N_USERS + N_EXTERNAL
acc_ids = [f"A{n:06d}" for n in rng.choice(900_000, n_people, replace=False) + 100_000]
user_ids, ext_ids = acc_ids[:N_USERS], acc_ids[N_USERS:]

def account_age_days(new_share):
    return int(rng.integers(5, 180)) if rng.random() < new_share else int(rng.integers(180, 3000))

people = {}
for a in acc_ids:
    people[a] = dict(city=pick(CNAMES, CW), bank=pick(BANKS, BW), created=START - pd.Timedelta(days=account_age_days(.08)))

mules = list(rng.choice(acc_ids, N_MULES, replace=False))
mule_set = set(mules)
mule_users = [m for m in mules if m in set(user_ids)]
for m in mules:  # newer on average, but overlapping with normal accounts
    if rng.random() < .55:
        people[m]["created"] = START + pd.Timedelta(days=int(rng.integers(-150, 90)))

users = {}
for u in user_ids:
    users[u] = dict(
        age_group=pick(["18-25", "26-35", "36-45", "46-60", "60+"], [.27, .33, .20, .14, .06]),
        app=pick(APPS, AW), os=pick(["Android", "iOS"], [.88, .12]), device=hexid("D"),
        activity=rng.gamma(1.6, 1.0), spend=rng.lognormal(0, .45), night=rng.random() < .07,
        upgrade_day=int(rng.integers(DAYS)) if rng.random() < .12 else None, new_device=hexid("D"),
        trips=[(int(s), int(s + rng.integers(2, 9)), pick(CNAMES)) for s in rng.integers(0, DAYS, rng.poisson(.8))])

merchants = {}
mnames = list(MCC)
mshare = np.array([MCC[k][0] for k in mnames]); mshare /= mshare.sum()
for i, n in enumerate(rng.choice(90_000, N_MERCHANTS + N_FAKE_MERCHANTS, replace=False) + 10_000):
    fake = i >= N_MERCHANTS
    new = rng.random() < .07
    created = (START + pd.Timedelta(days=int(rng.integers(-60, 140))) if (fake or new)
               else START - pd.Timedelta(days=int(rng.integers(90, 2500))))
    merchants[f"M{n:05d}"] = dict(category=pick(["shopping", "entertainment", "travel", "recharge", "utilities"]) if fake else pick(mnames, mshare),
                                  city=pick(CNAMES, CW), bank=pick(BANKS, BW), created=created, fake=fake)
real_merchants = [m for m, v in merchants.items() if not v["fake"]]
fake_merchants = [m for m, v in merchants.items() if v["fake"]]
by_city_cat, by_cat = {}, {}
for m in real_merchants:
    v = merchants[m]
    by_city_cat.setdefault((v["city"], v["category"]), []).append(m)
    by_cat.setdefault(v["category"], []).append(m)

honest_people = [a for a in acc_ids if a not in mule_set]
for u, p in users.items():
    p["contacts"] = list(rng.choice(honest_people, int(rng.integers(4, 18)), replace=False))
    home = people[u]["city"]
    p["fav"] = {}
    for cat in mnames:
        pool = by_city_cat.get((home, cat)) or by_cat[cat]
        p["fav"][cat] = list(rng.choice(pool, min(len(pool), int(rng.integers(1, 4))), replace=False))

# ---------------- row builder ----------------
def location(u, day):
    for s, e, c in users[u]["trips"]:
        if s <= day <= e:
            return c
    return people[u]["city"]

def device_of(u, day):
    p = users[u]
    return p["new_device"] if p["upgrade_day"] is not None and day >= p["upgrade_day"] else p["device"]

def row(u, payee, t, amount, mode, device=None, city=None, status="SUCCESS", reason="", fraud="", episode="", network=None):
    day = (t - START).days
    city = city or location(u, day)
    lat, lon = CITIES[city][0], CITIES[city][1]
    is_m = payee.startswith("M")
    payee_created = merchants[payee]["created"] if is_m else people[payee]["created"]
    if t < payee_created:  # a payee must exist before it can be paid
        (merchants if is_m else people)[payee]["created"] = t.normalize() - pd.Timedelta(days=int(rng.integers(1, 20)))
    return dict(timestamp=t.floor("s"), payer_id=u, payee_id=payee, txn_type="P2M" if is_m else "P2P",
                initiation_mode=mode, amount=round(float(np.clip(amount, 1, LIMIT)), 2), status=status,
                failure_reason=reason, payer_bank=people[u]["bank"], psp_app=users[u]["app"],
                device_id=device or device_of(u, day), device_os=users[u]["os"],
                network_type=network or pick(["4G", "5G", "WiFi"], [.30, .42, .28]), txn_city=city,
                latitude=round(lat + rng.normal(0, .05), 4), longitude=round(lon + rng.normal(0, .05), 4),
                _fraud=fraud, _episode=episode)

def human_amount(x):
    r = rng.random()
    if x > 100 and r < .45:
        step = 10 if x < 500 else 100 if x < 5000 else 500
        return max(step, round(x / step) * step)
    return round(x) if r < .85 else x

# ---------------- legitimate behaviour ----------------
act = np.array([users[u]["activity"] for u in user_ids]); act /= act.sum()
# weekends, month start and a March festival bump
dw = np.ones(DAYS)
for d in range(DAYS):
    date = START + pd.Timedelta(days=d)
    dw[d] *= 1.12 if date.dayofweek >= 5 else 1.0
    dw[d] *= 1.12 if date.day <= 5 else 1.0
    dw[d] *= 1.0 + .12 * d / DAYS
    dw[d] *= 1.2 if date.month == 3 and 2 <= date.day <= 5 else 1.0
dw /= dw.sum()

def legit_event():
    u = user_ids[rng.choice(N_USERS, p=act)]
    p = users[u]
    day = int(rng.choice(DAYS, p=dw))
    t = rand_time(day, night_bias=.35 if p["night"] else .012)
    city = location(u, day)
    r = rng.random()
    if r < .63:  # merchant payment
        cat = pick(mnames, mshare)
        _, med, sig, op, cl = MCC[cat]
        if not (op <= t.hour < cl) and rng.random() < .9:
            t = t.normalize() + pd.Timedelta(hours=int(rng.integers(op, cl)), seconds=int(rng.integers(3600)))
        if city != people[u]["city"]:
            payee = pick(by_city_cat.get((city, cat)) or by_cat[cat])
        elif rng.random() < .78:
            payee = pick(p["fav"][cat])
        else:
            payee = pick(by_city_cat.get((city, cat)) or by_cat[cat])
        mode = pick(["qr_scan", "intent", "collect"], [.30, .64, .06] if cat in ("shopping", "recharge", "utilities", "travel", "entertainment", "education") else [.94, .05, .01])
        return [row(u, payee, t, human_amount(rng.lognormal(np.log(med * p["spend"]), sig)), mode)]
    # person to person
    new_payee = rng.random() < .11
    payee = pick(honest_people) if new_payee else pick(p["contacts"])
    if rng.random() < .006:  # genuine one-off payments into accounts later abused as mules
        payee = pick(mules)
    if payee == u:
        payee = p["contacts"][0] if p["contacts"][0] != u else p["contacts"][1]
    amt = rng.lognormal(np.log(600 * p["spend"]), 1.35)
    if rng.random() < .025:  # rent, fees, family support, big purchases
        amt = rng.lognormal(np.log(18_000), .75)
    mode = pick(["mobile_number", "vpa_id", "qr_scan"], [.60, .22, .18])
    first = row(u, payee, t, human_amount(amt), mode)
    out = [first]
    if rng.random() < .008:  # genuine burst: splitting bills, paying several people
        for k in range(int(rng.integers(2, 5))):
            out.append(row(u, pick(p["contacts"]), t + pd.Timedelta(seconds=int(60 * (k + 1) + rng.integers(50))),
                           human_amount(rng.lognormal(np.log(500), .7)), "mobile_number"))
    return [x for x in out if x["payer_id"] != x["payee_id"]]

def add_failures(rows):
    out = []
    for x in rows:
        if rng.random() < .022:
            reason = pick(["WRONG_PIN", "BANK_TIMEOUT", "INSUFFICIENT_FUNDS"], [.34, .38, .28])
            failed = dict(x, status="FAILED", failure_reason=reason)
            out.append(failed)
            if rng.random() < .65:  # retry
                out.append(dict(x, timestamp=x["timestamp"] + pd.Timedelta(seconds=int(rng.integers(20, 240)))))
        else:
            out.append(x)
    return out

# ---------------- fraud episodes ----------------
fraud_rows, ep_no = [], 0
def new_ep():
    global ep_no
    ep_no += 1
    return f"E{ep_no:04d}"

mule_start = {m: int(rng.integers(0, DAYS - 35)) for m in mules}
def active_mule(day, exclude):
    live = [m for m in mules if mule_start[m] <= day <= mule_start[m] + 45 and m != exclude]
    return pick(live) if live else pick([m for m in mules if m != exclude])

victims_pool = [u for u in user_ids if u not in mule_set]
vw = np.array([users[u]["activity"] ** .5 * (1.5 if users[u]["age_group"] in ("60+", "18-25") else 1) for u in victims_pool]); vw /= vw.sum()
def victim():
    return victims_pool[rng.choice(len(victims_pool), p=vw)]

def other_city(c):
    return pick([x for x in CNAMES if x != c])

def account_takeover():
    u, ep = victim(), new_ep()
    day = int(rng.integers(5, DAYS))
    t = rand_time(day, night_bias=.45)
    dev = hexid("D") if rng.random() < .88 else device_of(u, day)
    city = other_city(people[u]["city"]) if rng.random() < .45 else location(u, day)
    mule = active_mule(day, u)
    if rng.random() < .35:
        for _ in range(int(rng.integers(1, 4))):
            fraud_rows.append(row(u, mule, t, rng.uniform(500, 10000), "vpa_id", dev, city, "FAILED", "WRONG_PIN", "account_takeover", ep))
            t += pd.Timedelta(seconds=int(rng.integers(20, 120)))
    if rng.random() < .4:  # small test payment
        fraud_rows.append(row(u, mule, t, pick([1, 2, 10, 100]), "vpa_id", dev, city, fraud="account_takeover", episode=ep))
        t += pd.Timedelta(minutes=float(rng.uniform(1, 8)))
    for _ in range(int(rng.integers(1, 5))):
        if rng.random() < .25:
            mule = active_mule(day, u)
        amt = rng.choice([rng.lognormal(np.log(5500), 1.0), rng.choice([1999, 4999, 9999, 19999, 49999], p=[.3, .35, .2, .1, .05])], p=[.8, .2])
        fraud_rows.append(row(u, mule, t, amt, pick(["vpa_id", "mobile_number"]), dev, city, fraud="account_takeover", episode=ep))
        t += pd.Timedelta(minutes=float(rng.exponential(6) + .5))

def social_engineering():  # fake police / KYC / investment: victim's own phone and location
    u, ep = victim(), new_ep()
    day = int(rng.integers(5, DAYS))
    t = rand_time(day)
    mule = active_mule(day, u)
    for k in range(int(rng.choice([1, 2, 3, 4], p=[.45, .3, .17, .08]))):
        if k and rng.random() < .5:
            t += pd.Timedelta(days=int(rng.integers(1, 6)), hours=float(rng.uniform(-2, 2)))
            if t >= START + pd.Timedelta(days=DAYS):
                break
        amt = rng.lognormal(np.log(5500 * (1 + .4 * k) * users[u]["spend"]), 1.1)
        fraud_rows.append(row(u, mule, t, human_amount(amt), pick(["vpa_id", "mobile_number", "qr_scan"], [.5, .35, .15]), fraud="social_engineering", episode=ep))
        t += pd.Timedelta(minutes=float(rng.uniform(4, 45)))

def qr_scam():  # fake buyer or refund QR
    u, ep = victim(), new_ep()
    day = int(rng.integers(0, DAYS))
    t = rand_time(day)
    mule = active_mule(day, u)
    amt = rng.lognormal(np.log(1800), 1.1)
    for _ in range(int(rng.choice([1, 2, 3], p=[.65, .25, .10]))):
        fraud_rows.append(row(u, mule, t, human_amount(amt), "qr_scan", fraud="qr_scam", episode=ep))
        t += pd.Timedelta(minutes=float(rng.uniform(1, 10)))
        amt *= rng.uniform(1, 2)

def remote_access():  # screen sharing app, victim's device, rapid drain
    u, ep = victim(), new_ep()
    day = int(rng.integers(5, DAYS))
    t = rand_time(day)
    mule = active_mule(day, u)
    amt = rng.lognormal(np.log(2800), .9)
    for _ in range(int(rng.integers(2, 6))):
        fraud_rows.append(row(u, mule, t, human_amount(amt), pick(["vpa_id", "mobile_number"]), fraud="remote_access", episode=ep))
        t += pd.Timedelta(seconds=int(rng.integers(45, 420)))
        amt *= rng.uniform(.8, 1.7)

def fake_merchant():  # one campaign, many victims
    ep = new_ep()
    m = pick(fake_merchants)
    born = max(0, (merchants[m]["created"] - START).days)
    start = min(DAYS - 12, born + int(rng.integers(0, 30)))
    price = pick([499, 999, 1499, 1999, 2999, 4999])
    for _ in range(int(rng.integers(5, 18))):
        u = victim()
        t = rand_time(start + int(rng.integers(0, 12)))
        amt = price if rng.random() < .7 else price * rng.uniform(.8, 2.5)
        fraud_rows.append(row(u, m, t, human_amount(amt), pick(["intent", "qr_scan", "collect"], [.45, .35, .20]), fraud="fake_merchant", episode=ep))

for fn, n in [(account_takeover, 130), (social_engineering, 190), (qr_scam, 200), (remote_access, 60), (fake_merchant, 25)]:
    for _ in range(n):
        fn()

def cap_daily(rows):
    """Decline outgoing payments that would cross the daily cap."""
    spent = {}
    for x in sorted(rows, key=lambda r: r["timestamp"]):
        if x["status"] != "SUCCESS":
            continue
        k = (x["payer_id"], x["timestamp"].date())
        if spent.get(k, 0) + x["amount"] > LIMIT:
            x["status"], x["failure_reason"] = "FAILED", "LIMIT_EXCEEDED"
        else:
            spent[k] = spent.get(k, 0) + x["amount"]
    return rows

fraud_rows = cap_daily(fraud_rows)

# mules that are also observed payers forward the money onward
forward = []
for x in fraud_rows:
    m = x["payee_id"]
    if m in mule_users and x["status"] == "SUCCESS" and rng.random() < .8:
        t = x["timestamp"] + pd.Timedelta(minutes=float(rng.exponential(25) + 2))
        nxt = pick([k for k in mules if k != m])
        forward.append(row(m, nxt, t, x["amount"] * rng.uniform(.85, .99), pick(["vpa_id", "mobile_number"]), fraud="mule_forwarding", episode=x["_episode"]))
fraud_rows += cap_daily(forward)
end = START + pd.Timedelta(days=DAYS)
fraud_rows = [x for x in fraud_rows if x["timestamp"] < end]

legit, need = [], N_ROWS - len(fraud_rows)
while len(legit) < need + 500:
    legit += add_failures(legit_event())
legit = [x for x in cap_daily(legit) if x["timestamp"] < end]
legit = [legit[i] for i in sorted(rng.choice(len(legit), need, replace=False))]

# ---------------- assemble ----------------
df = pd.DataFrame(cap_daily(legit + fraud_rows)).sort_values(["timestamp", "payer_id", "payee_id"], kind="stable").reset_index(drop=True)
df.insert(0, "txn_id", [f"T{i:07d}" for i in range(1, len(df) + 1)])
true = (df["_fraud"] != "").astype(int)
# imperfect labels: some fraud is never reported, a few genuine payments get disputed
obs = true.copy()
unreported = (true == 1) & (rng.random(len(df)) < np.where(df["_fraud"] == "mule_forwarding", .35, .08))
disputed = (true == 0) & (rng.random(len(df)) < .0004)
obs[unreported] = 0
obs[disputed] = 1
df["is_fraud"] = obs

out = Path(__file__).parent / "data"
out.mkdir(exist_ok=True)
gt = pd.DataFrame({"txn_id": df.txn_id, "true_is_fraud": true, "fraud_type": df["_fraud"].replace("", "none"), "episode_id": df["_episode"]})
df.drop(columns=["_fraud", "_episode"]).to_csv(out / "transactions.csv", index=False)
gt.to_csv(out / "ground_truth.csv", index=False)
pd.DataFrame([dict(payer_id=u, age_group=users[u]["age_group"], home_city=people[u]["city"],
                   account_open_date=people[u]["created"].date()) for u in user_ids]).sort_values("payer_id").to_csv(out / "users.csv", index=False)
used = set(df.payee_id)
rows = []
for pid in sorted(used):
    m = pid.startswith("M")
    v = merchants[pid] if m else people[pid]
    rows.append(dict(payee_id=pid, payee_type="merchant" if m else "person", merchant_category=v["category"] if m else "",
                     payee_city=v["city"], payee_bank=v["bank"], account_open_date=v["created"].date()))
pd.DataFrame(rows).to_csv(out / "payees.csv", index=False)
print(len(df), "rows | true fraud", int(true.sum()), f"({true.mean():.2%}) | labelled", int(obs.sum()))
