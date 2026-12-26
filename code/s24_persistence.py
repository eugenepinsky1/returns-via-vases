"""Section 5.6: does a vessel's shape persist from one calendar year to the next, and does it add to
volatility in predicting next year's tail losses?

For each fund and calendar year with at least 200 trading days (1999-2026): the standard deviation of
daily log returns; the Gini coefficient G of squared demeaned returns; the share of variance on the most
volatile 1% of days; the L-kurtosis tau_4; the worst day (largest one-day loss); and the maximum
drawdown of the log price within the year. Each fund-year is paired with the fund's next year.

1. Persistence: Spearman correlation of each measure with its value a year later, pooled over funds,
   and the mean over years of the Spearman correlation across the ten funds (relative persistence).
2. Prediction: OLS of next year's log worst day, log maximum drawdown and log volatility on this
   year's log volatility, without and with this year's G (or top-1% share).
3. Same year: Spearman correlation of G with the worst day divided by the standard deviation.

Intervals: 95% percentile intervals from 2000 resamples of whole years (all funds of a year move
together), seed 20261225.

Writes persistence.csv (each statistic with its interval) and persistence_pairs.csv (the fund-year
pairs). Reads log_returns.csv from the data folder.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns, gini

B, SEED = 2000, 20261225


def tau4(x):
    x = np.sort(x); n = len(x); i = np.arange(1, n + 1)
    b = [np.mean(x * np.prod([(i - 1 - k) / (n - 1 - k) for k in range(j)], axis=0)) for j in range(4)]
    return (20 * b[3] - 30 * b[2] + 12 * b[1] - b[0]) / (2 * b[1] - b[0])


def mdd(r):
    p = np.concatenate([[0.0], np.cumsum(r)])
    return np.max(np.maximum.accumulate(p) - p)


def yearly(lr):
    rows = []
    for f in lr.columns:
        for y, g in lr[f].groupby(lr.index.year):
            r = g.values
            if len(r) < 200:
                continue
            d2 = (r - r.mean()) ** 2; k = int(np.ceil(0.01 * len(r)))
            rows.append(dict(fund=f, year=y, n=len(r), sd=r.std(), G=gini(d2),
                             top1=np.sort(d2)[-k:].sum() / d2.sum(), tau4=tau4(r), worst=-r.min(), mdd=mdd(r)))
    return pd.DataFrame(rows)


def ols(X, y):
    X1 = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X1, y, rcond=None)[0]
    return b, 1 - np.sum((y - X1 @ b) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    data, out = parse_args(__doc__)
    Y = yearly(load_returns(data))
    nxt = Y.copy(); nxt['year'] -= 1
    P = Y.merge(nxt, on=['fund', 'year'], suffixes=('', '_n')).sort_values(['year', 'fund']).reset_index(drop=True)
    P['lsd'] = np.log(P.sd)
    for v in ['worst', 'mdd', 'sd']:
        P[f'l{v}_n'] = np.log(P[f'{v}_n'])
    P['ratio_n'] = P.worst_n / P.sd_n

    years = np.sort(P.year.unique()); idx = {y: np.flatnonzero(P.year.values == y) for y in years}
    rng = np.random.default_rng(SEED)
    draws = [np.concatenate([idx[y] for y in rng.choice(years, len(years), replace=True)]) for _ in range(B)]

    stats_ = {}
    def add(name, fn):
        est = fn(P); bs = [fn(P.iloc[d]) for d in draws]
        lo, hi = np.percentile(bs, [2.5, 97.5]); stats_[name] = (est, lo, hi)

    for v in ['sd', 'G', 'top1', 'tau4']:
        add(f'persist_pooled_{v}', lambda D, v=v: stats.spearmanr(D[v], D[v + '_n'])[0])
        add(f'persist_within_year_{v}', lambda D, v=v: np.mean([stats.spearmanr(g[v], g[v + '_n'])[0]
                                                                for _, g in D.groupby('year')]))
    for y in ['lworst_n', 'lmdd_n', 'lsd_n']:
        stats_[f'r2_{y}_sd_only'] = (ols(P[['lsd']].values, P[y].values)[1], np.nan, np.nan)
        for c in ['G', 'top1']:
            add(f'coef_{y}_{c}', lambda D, y=y, c=c: ols(D[['lsd', c]].values, D[y].values)[0][2])
            stats_[f'r2_{y}_sd_{c}'] = (ols(P[['lsd', c]].values, P[y].values)[1], np.nan, np.nan)
    add('spearman_G_ratio_next', lambda D: stats.spearmanr(D.G, D.ratio_n)[0])
    add('spearman_sd_worst_next', lambda D: stats.spearmanr(D.sd, D.worst_n)[0])
    stats_['spearman_G_ratio_same_year'] = (stats.spearmanr(Y.G, Y.worst / Y.sd)[0], np.nan, np.nan)
    stats_['fund_year_pairs'] = (len(P), np.nan, np.nan)

    S = pd.DataFrame([(k, *v) for k, v in stats_.items()], columns=['statistic', 'estimate', 'lo95', 'hi95'])
    S.round(4).to_csv(out / 'persistence.csv', index=False)
    P.round(6).to_csv(out / 'persistence_pairs.csv', index=False)
    print(S.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
