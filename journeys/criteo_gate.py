"""    python journeys/criteo_gate.py <directory holding criteo_attribution_dataset.tsv.gz>

Memory gate on Criteo attribution: does a user's own history improve prediction of the
next response beyond the impression's context? Time split: train before day 21, test after."""
import sys, json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss
D = sys.argv[1]
df = pd.read_csv(D + '/criteo_attribution_dataset.tsv.gz', sep='\t')
df = df[df.uid % 4 == 0].reset_index(drop=True)  # a quarter of users, whole histories kept
print('rows', len(df), 'users', df.uid.nunique(), flush=True)
cats = [f'cat{i}' for i in range(1, 10)]
print('cardinalities', {c: int(df[c].nunique()) for c in cats + ['campaign']}, flush=True)
g = df.groupby('uid')
df['pos'] = g.cumcount()
df['prev_clicks'] = g.click.cumsum() - df.click
df['prev_click_rate'] = np.where(df.pos > 0, df.prev_clicks / df.pos.clip(lower=1), np.nan)
df['since_prev'] = df.timestamp - g.timestamp.shift(1)
df['prev_click'] = g.click.shift(1)
df['prev_same_campaign'] = (g.campaign.shift(1) == df.campaign).astype(float).where(df.pos > 0)
gc = df.groupby(['uid', 'campaign'])
df['pos_campaign'] = gc.cumcount()
df['prev_clicks_campaign'] = gc.click.cumsum() - df.click
first = g.timestamp.transform('min'); df['age'] = df.timestamp - first
# conversions already known at this moment (conversion time is in the past)
known = ((df.conversion == 1) & (df.conversion_timestamp < df.timestamp)).astype(int)
df['known_conversion'] = known.groupby(df.uid).cummax()
df['tslc'] = df.time_since_last_click.where(df.time_since_last_click >= 0)
df['hour'] = (df.timestamp % 86400) // 3600; df['dow'] = (df.timestamp // 86400) % 7
for c in cats + ['campaign']: df[c] = df[c].astype('category').cat.codes
context = cats + ['campaign', 'hour', 'dow']
memory = ['pos', 'prev_clicks', 'prev_click_rate', 'since_prev', 'prev_click', 'prev_same_campaign', 'pos_campaign', 'prev_clicks_campaign', 'age', 'known_conversion', 'tslc']
day = df.timestamp / 86400
tr, te = df[day < 21], df[day >= 21]
print('train', len(tr), 'test', len(te), flush=True)
P = dict(objective='binary', learning_rate=0.08, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.9, lambda_l2=1.0, verbose=-1, num_threads=4, max_cat_to_onehot=16, cat_smooth=50)
res = {}
for target in ('click', 'conversion'):
    base = tr[target].mean(); pred = {}
    for name, feats in (('context only', context), ('context + user history', context + memory), ('user history only', memory)):
        cat = [f for f in feats if f in cats + ['campaign']]
        m = lgb.train(P, lgb.Dataset(tr[feats], tr[target], categorical_feature=cat), 300)
        p = m.predict(te[feats]); pred[name] = p
        res[target, name] = dict(log_loss=log_loss(te[target], p), auc=roc_auc_score(te[target], p))
        print(target, name, res[target, name], flush=True)
        if name == 'context + user history':
            imp = sorted(zip(m.feature_importance('gain'), feats), reverse=True)[:8]; print('   top gain', [(f, round(g / sum(m.feature_importance('gain')), 3)) for g, f in imp], flush=True)
    print(target, 'constant', log_loss(te[target], np.full(len(te), base)), flush=True)
    y = te[target].values
    for lo, hi in ((0, 0), (1, 2), (3, 9), (10, 10**9)):
        m_ = ((te.pos >= lo) & (te.pos <= hi)).values
        a, b = log_loss(y[m_], pred['context only'][m_], labels=[0, 1]), log_loss(y[m_], pred['context + user history'][m_], labels=[0, 1])
        print(f'  {target} earlier impressions {lo}-{hi}: n {m_.sum()} rate {y[m_].mean():.3f} log loss context {a:.4f} with history {b:.4f} ({100 * (a - b) / a:.1f}% lower) auc {roc_auc_score(y[m_], pred["context only"][m_]):.3f} -> {roc_auc_score(y[m_], pred["context + user history"][m_]):.3f}', flush=True)
json.dump({f'{t} | {n}': v for (t, n), v in res.items()}, open(D + '/criteo_gate.json', 'w'), indent=1)
