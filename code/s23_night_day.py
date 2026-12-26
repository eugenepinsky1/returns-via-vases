"""Section 9, "Night and Day": each day's log return split into a night return (previous close to
open) and a day return (open to close), the volumes of the three vessels, their shapes and their drift
(Figure 28, fig_night_day; Table 12).

Usage: python code/s23_night_day.py [--data data/etf_data] [--out output]
Reads the raw daily files raw/<TICKER>.csv (Open, Close, Adj Close) from the data folder, from
22 December 1998. The open is put on the adjusted scale with the day's adjustment factor
Adj Close / Close, so that dividends and splits fall in the night. With a_t the adjusted open and c_t
the adjusted close, the night return is ln(a_t / c_{t-1}) and the day return ln(c_t / a_t); they add
up to the close-to-close log return ln(c_t / c_{t-1}) exactly.

For each fund, writes night_day.csv with: the shares of the close-to-close variance carried by the
night, by the day and by the cross term 2 cov; the night-day correlation; H (mean absolute deviation
about the median, per cent) of the three; the Gini coefficient of squared demeaned returns and the
share of variance on the most volatile 1% of periods; the mean return per night and per day (basis
points); the share of days whose open equals the previous close (a sign of a stale open); and the
night share of variance recomputed without those days and over 2005-2026.
Also writes table_night_day.tex (rows of Table 12), fig_night_day.png (Figure 28) and night_day_noise.csv
(the cross term over the full sample and 2011-2026, the bound it puts on each fund's opening error, and
SPY's night share less an opening error of 3.5 bp).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, set_style, panel_letter, gini, latex_num, ORG

FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]
NIGHT, DAY, FULL = '#1f4e8c', '#e08214', '#7f7f7f'   # night navy, day amber, close to close grey (green and red mean up and down days)


def split(data, f):
    d = pd.read_csv(Path(data) / 'raw' / f'{f}.csv', index_col=0, parse_dates=True)
    d = d[d.index >= '1998-12-22']
    fac = d['Adj Close'] / d['Close']; ao = d['Open'] * fac; ac = d['Adj Close']
    rn = np.log(ao / ac.shift(1)).dropna(); rd = np.log(ac / ao).loc[rn.index]; rc = np.log(ac / ac.shift(1)).loc[rn.index]
    assert np.allclose(rn + rd, rc)
    stale = (d['Open'] == d['Close'].shift(1)).loc[rn.index]
    return rc, rn, rd, stale


def shape(x):
    x = np.asarray(x); dev2 = (x - x.mean()) ** 2; k = max(1, len(x) // 100)
    return dict(var=dev2.mean(), H=np.mean(np.abs(x - np.median(x))), gini=gini(dev2),
                top1=np.sort(dev2)[-k:].sum() / dev2.sum())


def shares(rc, rn, rd):
    vc = rc.var(ddof=0); return rn.var(ddof=0) / vc, rd.var(ddof=0) / vc, 2 * np.cov(rn, rd, ddof=0)[0, 1] / vc


def main():
    data, out = parse_args(__doc__)
    rows, series = [], {}
    for f in FUNDS:
        rc, rn, rd, stale = split(data, f)
        series[f] = (rc, rn, rd)
        sc, sn, sd = shape(rc), shape(rn), shape(rd)
        n_s, d_s, x_s = shares(rc, rn, rd)
        keep = ~stale
        n_clean = shares(rc[keep], rn[keep], rd[keep])[0]
        late = rc.index >= '2005-01-01'
        n_late = shares(rc[late], rn[late], rd[late])[0]
        rows.append(dict(ticker=f, n=len(rc), night_share=n_s, day_share=d_s, cross_share=x_s,
                         corr=np.corrcoef(rn, rd)[0, 1], H_full=100 * sc['H'], H_night=100 * sn['H'], H_day=100 * sd['H'],
                         gini_full=sc['gini'], gini_night=sn['gini'], gini_day=sd['gini'],
                         top1_full=sc['top1'], top1_night=sn['top1'], top1_day=sd['top1'],
                         mean_night_bp=1e4 * rn.mean(), mean_day_bp=1e4 * rd.mean(),
                         sharpe_night=rn.mean() / rn.std(ddof=0), sharpe_day=rd.mean() / rd.std(ddof=0),
                         stale_pct=100 * stale.mean(), night_share_no_stale=n_clean, night_share_2005=n_late))
    t = pd.DataFrame(rows); t.round(5).to_csv(out / 'night_day.csv', index=False)
    pd.set_option('display.width', 250); print(t.round(3).to_string(index=False))
    with open(out / 'table_night_day.tex', 'w') as fh:
        for _, x in t.iterrows():
            fh.write(f"{x.ticker} & {latex_num(x.night_share, 2)} & {latex_num(x.day_share, 2)} & {latex_num(x.cross_share, 2)} & "
                     f"{latex_num(x.H_night, 2)} & {latex_num(x.H_day, 2)} & {latex_num(x.gini_night, 2)} & {latex_num(x.gini_day, 2)} & "
                     f"{latex_num(100 * x.top1_night, 0)} & {latex_num(100 * x.top1_day, 0)} & "
                     f"{latex_num(x.mean_night_bp, 1)} & {latex_num(x.mean_day_bp, 1)} & {latex_num(x.night_share_no_stale, 2)}\\\\\n")
    print(open(out / 'table_night_day.tex').read())
    # Opening noise (Section 9): if efficient night and day returns are not negatively correlated,
    # sigma_e^2 <= -cov(night, day); SPY's opening error of 3.5 bp (2011-2026) is from Pinsky (2027, Risks).
    nz = []
    for f in FUNDS:
        rc, rn, rd = series[f]
        for lab, start in [('full', '1998-01-01'), ('2011-2026', '2011-01-01')]:
            m = rn.index >= start; n_, d_, c_ = rn[m], rd[m], rc[m]
            cov = np.cov(n_, d_, ddof=0)[0, 1]; v = c_.var(ddof=0)
            row = dict(fund=f, period=lab, cross_share=2 * cov / v, noise_bound_bp=1e4 * np.sqrt(max(-cov, 0.0)),
                       night_share=n_.var(ddof=0) / v)
            if f == 'SPY': row['night_share_less_3.5bp'] = (n_.var(ddof=0) - 3.5e-4 ** 2) / v
            nz.append(row)
    pd.DataFrame(nz).round(4).to_csv(out / 'night_day_noise.csv', index=False)

    # ---------------------------------------------------------------- Figure 28
    plt = set_style()
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), layout='constrained')
    rc, rn, rd = series['SPY']
    ax = axs[0, 0]
    for x, lab, col, ls in ((rc, 'close to close', FULL, '-'), (rn, 'night', NIGHT, '-'), (rd, 'day', DAY, '--')):
        a = np.sort(np.abs(x.values - x.mean())) * 100; h = (np.arange(1, len(a) + 1) - 0.5) / len(a); keep = h <= 0.995
        ax.plot(a[keep], h[keep], color=col, ls=ls, lw=1.3, label=lab)
    ax.set_xlabel('half-width |r − mean| (% a day)'); ax.set_ylabel('rank of the period'); ax.set_xlim(0, 4.5); ax.set_ylim(0, 1)
    ax.legend(loc='lower right', fontsize=7)
    ax.set_title('SPY: three re-stacked vessels', fontsize=9)
    panel_letter(ax, 'a', dx=-0.16)

    ax = axs[0, 1]
    for x, lab, col, ls in ((rc, 'close to close', FULL, '-'), (rn, 'night', NIGHT, '-'), (rd, 'day', DAY, '--')):
        d2 = np.sort((x.values - x.mean()) ** 2)[::-1]; cum = np.cumsum(d2) / d2.sum(); q = np.arange(1, len(d2) + 1) / len(d2)
        ax.plot(100 * q, 100 * cum, color=col, ls=ls, lw=1.3, label=lab)
    ax.set_xscale('log'); ax.set_xlim(0.05, 100); ax.set_ylim(0, 100)
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(['0.1', '1', '10', '100'])
    ax.set_xlabel('most volatile share of periods (%)'); ax.set_ylabel('share of variance (%)')
    ax.set_title('SPY: fill from the rim', fontsize=9)
    panel_letter(ax, 'b', dx=-0.16)

    ax = axs[1, 0]
    y = np.arange(len(t))
    ax.barh(y, t.night_share, color=NIGHT, label='night')
    ax.barh(y, t.day_share, left=t.night_share, color=DAY, label='day')
    ax.axvline(1, color='#1a1a1a', lw=0.8, ls=':')
    ax.set_yticks(y); ax.set_yticklabels(t.ticker); ax.invert_yaxis()
    ax.set_xlabel('share of close-to-close variance'); ax.set_xlim(0, 1.25)
    ax.legend(loc='lower center', bbox_to_anchor=(0.45, 1.0), ncols=2, fontsize=7)
    panel_letter(ax, 'c', dx=-0.16)

    ax = axs[1, 1]
    ax.barh(y - 0.2, t.mean_night_bp, height=0.38, color=NIGHT, label='per night')
    ax.barh(y + 0.2, t.mean_day_bp, height=0.38, color=DAY, label='per day')
    ax.axvline(0, color='#1a1a1a', lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(t.ticker); ax.invert_yaxis()
    ax.set_xlabel('mean log return (basis points)'); ax.set_xlim(-3.5, 7)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncols=2, fontsize=7)
    panel_letter(ax, 'd', dx=-0.16)
    # Shows: Night and day: (a,b) SPY's re-stacked vessels and fill curves for close-to-close, night and day returns; (c) variance shares per fund, day 64-82%; (d) mean return per night 2.2-5.5 bp, per day -2.6 to +0.5 bp.
    # Methods:
    # 1. Yahoo daily Open, Close and Adj Close, 23 Dec 1998 to 23 Dec 2026; opens scaled by Adj Close / Close.
    # 2. Night = ln(adjusted open / previous adjusted close); day = ln(adjusted close / adjusted open); they sum to the close-to-close log return.
    # 3. (a) Sorted |r - mean| against rank, drawn to the 99.5th percentile; (b) share of variance on the most volatile fraction of periods.
    # 4. (c) Night and day variance over close-to-close variance, stacked; the excess over 1 is minus the cross term 2 cov / var. (d) Mean log return per period.
    fig.savefig(out / 'fig_night_day.png')
    return fig


if __name__ == '__main__':
    main()
