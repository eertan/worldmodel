"""    python journeys/criteo_memory.py <directory holding criteo_attribution_dataset.tsv.gz>

Memory test on Criteo attribution. A model is trained on the first 14 days and then frozen.
On days 21 to 30 it is compared with and without memory: facts looked up from a store that keeps
being updated after training (each campaign's and each context value's response over the previous
day and previous three days). A model retrained up to day 21 shows what staleness costs.

A user's own earlier impressions are state, not memory, and every variant has them.
"""
import json, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import log_loss, roc_auc_score

D = sys.argv[1]
FREEZE, TEST = 14, 21
df = pd.read_csv(D + "/criteo_attribution_dataset.tsv.gz", sep="\t")
df["day"] = (df.timestamp // 86400).astype(int)
days = np.arange(df.day.max() + 1)


def store(key):
    """Per (key, day): what was observed over the previous day and previous three days."""
    keys = [key] if key else []
    by = df.groupby(keys + ["day"]).agg(n=("click", "size"), clicks=("click", "sum")).reset_index()
    conv = df[df.conversion == 1].drop_duplicates("conversion_id")
    conv = conv.assign(day=(conv.conversion_timestamp // 86400).astype(int)).groupby(keys + ["day"]).size().rename("convs").reset_index()
    values = df[key].unique() if key else [0]
    if not key:
        by["k"], conv["k"], keys = 0, 0, ["k"]
    grid = pd.MultiIndex.from_product([values, days], names=keys + ["day"]).to_frame(index=False)
    t = grid.merge(by, how="left").merge(conv, how="left").fillna(0).sort_values(keys + ["day"])
    g = t.groupby(keys[0])
    out = t[keys + ["day"]].copy()
    name = key or "all"
    for w in (1, 3):
        n = sum(g.n.shift(i) for i in range(1, w + 1))
        out[f"{name}_n_{w}d"] = n
        out[f"{name}_click_{w}d"] = sum(g.clicks.shift(i) for i in range(1, w + 1)) / n.where(n >= 20)
        out[f"{name}_conv_{w}d"] = sum(g.convs.shift(i) for i in range(1, w + 1)) / n.where(n >= 20)
    return out.drop(columns=["k"], errors="ignore")


stores = {k: store(k) for k in ("campaign", "cat3", "cat7", None)}
first_seen = df.groupby("campaign").day.min()
df = df[df.uid % 4 == 0].reset_index(drop=True)
for k, s in stores.items():
    df = df.merge(s, how="left", on=([k] if k else []) + ["day"])
memory = [c for s in stores.values() for c in s.columns if c.endswith("d")]
print("rows", len(df), "memory features", len(memory), flush=True)

g = df.groupby("uid")
df["pos"] = g.cumcount()
df["prev_clicks"] = g.click.cumsum() - df.click
df["prev_click_rate"] = np.where(df.pos > 0, df.prev_clicks / df.pos.clip(lower=1), np.nan)
df["since_prev"] = df.timestamp - g.timestamp.shift(1)
df["prev_click"] = g.click.shift(1)
gc = df.groupby(["uid", "campaign"])
df["pos_campaign"] = gc.cumcount()
df["prev_clicks_campaign"] = gc.click.cumsum() - df.click
df["tslc"] = df.time_since_last_click.where(df.time_since_last_click >= 0)
df["hour"] = (df.timestamp % 86400) // 3600
df["new_campaign"] = df.campaign.map(first_seen) >= FREEZE
cats = [f"cat{i}" for i in range(1, 10)] + ["campaign"]
for c in cats:
    df[c] = df[c].astype("category").cat.codes
state = cats + ["hour", "pos", "prev_clicks", "prev_click_rate", "since_prev", "prev_click", "pos_campaign", "prev_clicks_campaign", "tslc"]

P = dict(objective="binary", learning_rate=0.08, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.9, lambda_l2=1.0,
         verbose=-1, num_threads=4, max_cat_to_onehot=16, cat_smooth=50)
te = df[df.day >= TEST]
print("test rows", len(te), "of which campaigns first seen after the freeze", int(te.new_campaign.sum()), flush=True)
res = {}
for target in ("click", "conversion"):
    y = te[target].values
    for cut, when in ((FREEZE, "frozen at day 14"), (TEST, "retrained to day 21")):
        tr = df[(df.day < cut) & (df.day >= 3)]  # the first three days have no full look-back
        for feats, what in ((state, "no memory"), (state + memory, "with memory")):
            m = lgb.train(P, lgb.Dataset(tr[feats], tr[target], categorical_feature=cats), 300)
            p = m.predict(te[feats])
            r = {"log_loss": log_loss(y, p), "auc": roc_auc_score(y, p)}
            for name, rows in (("days 21-25", (te.day <= 25).values), ("days 26-30", (te.day > 25).values), ("new campaigns", te.new_campaign.values)):
                if rows.any():
                    r[name] = log_loss(y[rows], p[rows], labels=[0, 1])
            res[f"{target} | {when} | {what}"] = r
            print(target, "|", when, "|", what, {k: round(v, 4) for k, v in r.items()}, flush=True)
            if what == "with memory":
                gain = m.feature_importance("gain")
                print("   memory share of gain", round(sum(v for v, f in zip(gain, feats) if f in memory) / gain.sum(), 3),
                      "top", [f for _, f in sorted(zip(gain, feats), reverse=True)[:6]], flush=True)
json.dump(res, open(D + "/criteo_memory.json", "w"), indent=1)
