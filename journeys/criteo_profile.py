import sys, numpy as np, pandas as pd
D = sys.argv[1]
cols = ['timestamp','uid','campaign','conversion','conversion_timestamp','conversion_id','attribution','click','click_pos','click_nb','cost','cpo','time_since_last_click']
df = pd.read_csv(D + '/criteo_attribution_dataset.tsv.gz', sep='\t', usecols=cols)
df.to_pickle(D + '/core.pkl')
print(df.shape); print(df.head(3).T)
print('days', df.timestamp.max() / 86400)
print('users', df.uid.nunique(), 'campaigns', df.campaign.nunique())
print('click rate', df.click.mean(), 'conversion flag rate', df.conversion.mean(), 'attributed', df.attribution.mean())
print('distinct conversions', df.conversion_id[df.conversion_id >= 0].nunique())
n = df.groupby('uid').size()
print('impressions per user quantiles', n.quantile([.5, .75, .9, .95, .99, .999]).to_dict(), 'max', n.max())
for k in (1, 2, 5, 10, 20): print(f'users with >= {k} impressions: {(n >= k).mean():.3f}; share of impressions from them: {n[n >= k].sum() / len(df):.3f}')
cu = df.groupby('uid').campaign.nunique()
print('campaigns per user quantiles', cu.quantile([.5, .9, .99]).to_dict())
g = df.groupby('uid')
df['pos'] = g.cumcount()
df['prev_clicks'] = g.click.cumsum() - df.click
print('click rate by position in the user history:')
for lo, hi in ((0, 0), (1, 1), (2, 4), (5, 9), (10, 19), (20, 10**9)):
    m = (df.pos >= lo) & (df.pos <= hi); print(f'  pos {lo}-{hi}: n {m.sum()} click {df.click[m].mean():.4f} conv {df.conversion[m].mean():.4f}')
print('click rate by earlier clicks (pos >= 1):')
for k in (0, 1, 2, 3):
    m = (df.pos >= 1) & ((df.prev_clicks == k) if k < 3 else (df.prev_clicks >= 3)); print(f'  earlier clicks {k}: n {m.sum()} click {df.click[m].mean():.4f} conv {df.conversion[m].mean():.4f}')
c = df.groupby('campaign').size().sort_values(ascending=False)
print('top 20 campaigns share of impressions', c.head(20).sum() / len(df), 'top 100', c.head(100).sum() / len(df))
