"""Observed check: bid prices against bidders' wage-violation and injury records (Online Resource 1, Section S10).

Not part of run_all.py, because the federal files must be downloaded by hand (osha.gov refuses automated
downloads). Put these three ZIP files in one folder and run  python src/run_txdot_check.py <folder>
  https://www.osha.gov/sites/default/files/ITA_300A_Summary_Data_2023_through_12-31-2024.zip
  https://www.osha.gov/sites/default/files/ITA_300A_Summary_Data_2024_through_12-31-2025.zip
  https://data.dol.gov/data-catalog/WHD/enforcement/WHD_enforcement.zip
Bids: data/txdot_bid_totals.csv, one total per project and bidder from the Texas Department of Transportation
bid tabulations (https://data.texas.gov/dataset/Bid-Tabulations/de7b-7dna; engineer's estimates excluded),
taken 22 December 2026; the source keeps only 24 months. Writes aggregate results only to
data/observed_txdot_check.csv: matching by company name can err, so no firm is listed with a record.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = Path(sys.argv[1])
SUF = {'INC','LLC','LTD','LP','LLP','CO','COMPANY','CORP','CORPORATION','INCORPORATED','LIMITED','THE','LC','PLLC','PC'}
def norm(x):
    if not isinstance(x, str): return ''
    x = x.upper().replace('&', ' AND ')
    x = re.split(r'\bDBA\b|\bD/B/A\b', x)[0]
    x = re.sub(r"[.']", '', x); x = re.sub(r'[^A-Z0-9]+', ' ', x)
    t = x.split()
    while t and t[-1] in SUF: t.pop()
    while t and t[0] == 'THE': t.pop(0)
    return ' '.join(t)
b = pd.read_csv(ROOT / 'data/txdot_bid_totals.csv')
b['v'] = b.vendor_name.map(norm)
b = b[(b.bid_total_usd > 0) & (b.v != '')].groupby(['project_id', 'v'], as_index=False).bid_total_usd.min().rename(columns={'bid_total_usd': 'bid'})
vendors = set(b.v); nbids = b.v.value_counts()
w = pd.read_csv(D / 'WHD_enforcement.zip', usecols=['TRADE_NM','LEGAL_NAME','ST_CD','NAIC_CD','CASE_VIOLTN_CNT','BW_ATP_AMT','CMP_ASSD','FINDINGS_END_DATE'], dtype=str, low_memory=False)
w = w[w.ST_CD == 'TX'].copy()
for c in ['CASE_VIOLTN_CNT','BW_ATP_AMT','CMP_ASSD']: w[c] = pd.to_numeric(w[c], errors='coerce').fillna(0)
w['t'] = w.TRADE_NM.map(norm); w['l'] = w.LEGAL_NAME.map(norm)
w['v'] = np.where(w.t.isin(vendors), w.t, np.where(w.l.isin(vendors), w.l, ''))
w = w[w.v != '']
i = pd.concat([pd.read_csv(D / (f + '.zip'), usecols=['establishment_name','company_name','state','naics_code','total_hours_worked','total_dafw_cases','total_djtr_cases','total_other_cases','total_deaths','year_filing_for'], low_memory=False)
               for f in ['ITA_300A_Summary_Data_2023_through_12-31-2024', 'ITA_300A_Summary_Data_2024_through_12-31-2025']])
i = i[i.state == 'TX'].copy()
i['c'] = i.company_name.map(norm); i['e'] = i.establishment_name.map(norm)
i['v'] = np.where(i.c.isin(vendors), i.c, np.where(i.e.isin(vendors), i.e, ''))
i = i[i.v != ''].drop_duplicates(['v','establishment_name','year_filing_for','total_hours_worked'])
i['cases'] = i[['total_dafw_cases','total_djtr_cases','total_other_cases','total_deaths']].sum(axis=1)
i = i[(i.total_hours_worked >= 2000) & (i.cases * 200000 / i.total_hours_worked <= 100)]
g = i.groupby('v')[['cases','total_hours_worked']].sum(); g = g[g.total_hours_worked >= 20000]
rate = (g.cases * 200000 / g.total_hours_worked).to_dict()
print('vendors', len(vendors), 'projects', b.project_id.nunique())
print('ITA matched vendors', len(rate), 'share of bids', round(b.v.isin(rate).mean(), 3), 'median TRC rate', round(float(np.median(list(rate.values()))), 2))
print('ITA NAICS of matched', i.naics_code.astype(str).str[:2].value_counts().head(5).to_dict())

projects = [(g.v.to_numpy(), np.log(g.bid.to_numpy())) for _, g in b.groupby('project_id') if len(g) > 1]
names = np.array(sorted(vendors)); idx = {n: k for k, n in enumerate(names)}
# all ordered pairs within a project: (vendor a, vendor b, log bid a - log bid b, project)
A, B, Dv = [], [], []
for vs, lb in projects:
    for x in range(len(vs)):
        for y in range(x + 1, len(vs)):
            A.append(idx[vs[x]]); B.append(idx[vs[y]]); Dv.append(lb[x] - lb[y])
A, B, Dv = map(np.array, (A, B, Dv))
low = [(np.array([idx[n] for n in vs]), int(np.argmin(lb))) for vs, lb in projects]
strata = pd.qcut(pd.Series([nbids[n] for n in names]).rank(method='first'), 5, labels=False).to_numpy()
rng = np.random.default_rng(20261222)

def stats(score):  # higher score = worse record; nan = no data
    sa, sb = score[A], score[B]
    m = ~np.isnan(sa) & ~np.isnan(sb) & (sa != sb)
    diff = np.where(sa[m] < sb[m], Dv[m], -Dv[m])  # log(better bid) - log(worse bid)
    dear = diff > 0
    ch, base = [], []
    for ids, k in low:
        s = score[ids]; ok = ~np.isnan(s)
        if not ok[k] or ok.sum() < 2 or np.all(s[ok] == s[ok][0]): continue
        worst = s > s[ok].min()
        ch.append(worst[k]); base.append(worst[ok].mean())
    return dict(pairs=int(m.sum()), better_dearer=float(dear.mean()) if m.any() else np.nan,
                prem_dear=float(np.expm1(np.median(diff[dear]))) if dear.any() else np.nan,
                prem_cheap=float(np.expm1(np.median(-diff[~dear]))) if (~dear).any() else np.nan,
                median_gap=float(np.expm1(np.median(diff))) if m.any() else np.nan,
                projects=len(ch), cheapest_not_best=float(np.mean(ch)) if ch else np.nan, chance=float(np.mean(base)) if base else np.nan)

rows = []

def test(label, score):
    r = stats(score)
    row = dict(comparison=label, bidders_with_record_data=int((~np.isnan(score)).sum()), **r)
    null = {'all': [], 'within_size': []}
    have = np.flatnonzero(~np.isnan(score))
    for _ in range(500):
        for key in null:
            s = score.copy()
            if key == 'all': s[have] = rng.permutation(score[have])
            else:
                for q in range(5):
                    h = have[strata[have] == q]; s[h] = rng.permutation(score[h])
            null[key].append(stats(s)['better_dearer'])
    print('\n##', label, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    for k, v in null.items():
        v = np.array(v)
        p = (1 + np.sum(np.abs(v - v.mean()) >= abs(r['better_dearer'] - v.mean()))) / (1 + len(v))
        row.update({f'null_{k}_low': np.quantile(v, .025), f'null_{k}_high': np.quantile(v, .975), f'p_{k}': p})
        print(f'   vendor-shuffle null ({k}): mean {v.mean():.3f}, 95% [{np.quantile(v,.025):.3f}, {np.quantile(v,.975):.3f}], p={p:.3f}')
    rows.append(row)

for since in ('2016', '2021'):
    x = w[(w.FINDINGS_END_DATE >= since) & ((w.CASE_VIOLTN_CNT > 0) | (w.BW_ATP_AMT > 0) | (w.CMP_ASSD > 0))]
    bad = set(x.v)
    print('\nWHD violators since', since, len(bad), 'share of bids', round(b.v.isin(bad).mean(), 3), 'back wages USD', int(x.BW_ATP_AMT.sum()), 'construction cases share', round(x.NAIC_CD.fillna('').str.startswith('23').mean(), 2))
    test(f'WHD violation since {since} (1) vs none (0)', np.array([1.0 if n in bad else 0.0 for n in names]))
test('OSHA ITA total recordable case rate 2023-24', np.array([rate.get(n, np.nan) for n in names]))
pd.DataFrame(rows).round(4).to_csv(ROOT / 'data/observed_txdot_check.csv', index=False)
