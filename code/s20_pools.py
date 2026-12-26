"""Section 8.1, "Drawdowns as Pools": the pools that the log-price path traps, the re-stacked
drawdown vessel, the bounds on the maximum drawdown, and the maximum drawdown against shuffled
orders of the same days (Figure 23, Table 11).

Usage: python code/s20_pools.py [--data data/etf_data] [--out output]
Reads daily log returns (log_returns.csv). The log price is the running sum of the log returns,
starting at 0 the day before the first return; the drawdown on a day is the running maximum of the
log price less the log price (in log units; the simple drawdown is 1 - exp(-D)). For each fund,
writes pools.csv with: the maximum drawdown (log and simple), the largest one-day loss and the sum of
all daily losses (the bounds of Proposition prop:pools), the share of days at a high, the mean and the
root-mean-square drawdown, sigma^2/(2 mu), and the maximum drawdown of 1000 random orders of the
same returns (seed 0): its median, 2.5th and 97.5th percentiles, and the share below the actual one.
Also writes table_pools.tex (rows of Table 11) and fig_pools.png (Figure 23).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns, set_style, panel_letter, latex_num, FOC, GREY, BLUE, ORG

FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]
NSHUF = 1000


def drawdown(r):
    p = np.concatenate([[0.0], np.cumsum(r)])
    return np.maximum.accumulate(p) - p, p


def main():
    data, out = parse_args(__doc__)
    R = load_returns(data)[FUNDS].dropna()
    rng = np.random.default_rng(0)
    rows = []
    for f in FUNDS:
        r = R[f].values; mu = r.mean(); s2 = r.var()
        D, _ = drawdown(r); mdd = D.max()
        sh = np.array([drawdown(rng.permutation(r))[0].max() for _ in range(NSHUF)])
        rows.append(dict(ticker=f, mdd_log=mdd, mdd_simple=1 - np.exp(-mdd), largest_loss=max(-r.min(), 0),
                         sum_losses=np.sum(np.maximum(-r, 0)), share_at_high=np.mean(D[1:] == 0),
                         mean_depth=D[1:].mean(), rms_depth=np.sqrt(np.mean(D[1:] ** 2)), scale=s2 / (2 * mu),
                         shuffle_median=np.median(sh), shuffle_lo=np.quantile(sh, 0.025), shuffle_hi=np.quantile(sh, 0.975),
                         share_shuffles_below=np.mean(sh < mdd)))
    t = pd.DataFrame(rows); t.round(5).to_csv(out / 'pools.csv', index=False)
    print(t.round(3).to_string(index=False))
    with open(out / 'table_pools.tex', 'w') as fh:
        for _, x in t.iterrows():
            fh.write(f"{x.ticker} & {latex_num(x.mdd_log, 2)} & {latex_num(100 * x.mdd_simple, 0)} & {latex_num(x.largest_loss, 3)} & "
                     f"{latex_num(x.sum_losses, 1)} & {latex_num(x.share_at_high, 3)} & {latex_num(x.mean_depth, 2)} & "
                     f"{latex_num(x.rms_depth, 2)} & {latex_num(x.scale, 2)} & {latex_num(x.shuffle_median, 2)} & "
                     f"{latex_num(x.share_shuffles_below, 2)}\\\\\n")
    print(open(out / 'table_pools.tex').read())

    # ---------------------------------------------------------------- Figure 23
    plt = set_style()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9), layout='constrained', gridspec_kw=dict(width_ratios=[1.55, 0.75, 1.15]))
    r = R['SPY'].values; D, p = drawdown(r)
    dates = np.r_[R.index[0] - pd.Timedelta(days=1), R.index].astype('datetime64[ns]')
    top = np.maximum.accumulate(p)
    ax = axs[0]
    ax.fill_between(dates, p, top, color='#9ec1e6', lw=0, label='water (drawdown)')
    ax.plot(dates, p, color='#1a1a1a', lw=0.7, label='log price')
    ax.plot(dates, top, color='#1f4e8c', lw=0.8, ls='--', label='running high')
    k = int(np.argmax(D)); j = k - int(np.argmax(top[k] == p[:k + 1][::-1]))
    ax.annotate('', xy=(dates[k], p[k]), xytext=(dates[k], top[k]), arrowprops=dict(arrowstyle='<->', color=ORG, lw=1))
    ax.text(dates[k] + np.timedelta64(450, 'D'), -0.3, f'deepest pool:\n{D[k]:.2f} ({100 * (1 - np.exp(-D[k])):.0f}%)',
            color=ORG, fontsize=7, va='center')
    ax.set_ylabel('SPY log price (0 = Dec 1998)'); ax.legend(loc='upper left', fontsize=7)
    panel_letter(ax, 'a', dx=-0.13)

    ax = axs[1]
    d = np.sort(D[1:]); hgt = (np.arange(1, len(d) + 1) - 0.5) / len(d)
    ax.fill_betweenx(hgt, -d, d, color='#9ec1e6', lw=0)
    ax.plot(d, hgt, color='#1f4e8c', lw=1); ax.plot(-d, hgt, color='#1f4e8c', lw=1)
    sh = np.mean(d == 0); md = d.mean()
    ax.axhline(sh, color='#6B6B6B', lw=0.6, ls=':')
    ax.text(-0.85, sh + 0.015, f'{100 * sh:.0f}% of days\nat a high', fontsize=7, va='bottom')
    ax.vlines([-md, md], 0, 0.97, color=ORG, lw=0.9, ls='--')
    ax.text(md + 0.04, 0.4, f'cylinder of\nequal capacity:\nmean depth\n{md:.2f}', color=ORG, fontsize=7, va='center')
    ax.text(0, 1.015, f'rim: {d[-1]:.2f}', fontsize=7, ha='center', va='bottom')
    ax.set_xlim(-0.9, 0.9); ax.set_ylim(0, 1.09)
    ax.set_xlabel('drawdown (log)'); ax.set_ylabel('rank of day')
    ax.set_xticks([-0.8, -0.4, 0, 0.4, 0.8]); ax.set_xticklabels(['0.8', '0.4', '0', '0.4', '0.8'])
    panel_letter(ax, 'b', dx=-0.3)

    ax = axs[2]
    tt = t.sort_values('share_shuffles_below').reset_index(drop=True)
    y = np.arange(len(tt))
    ax.hlines(y, tt.shuffle_lo, tt.shuffle_hi, color=GREY, lw=4, label='shuffled, 95%')
    ax.plot(tt.shuffle_median, y, '|', color='#6B6B6B', ms=8, mew=1.2, label='shuffled, median')
    cols = [FOC.get(f, '#1f4e8c') for f in tt.ticker]
    ax.scatter(tt.mdd_log, y, s=22, c=cols, zorder=5, label='actual')
    ax.set_yticks(y); ax.set_yticklabels([f'{a} ({b:.2f})' for a, b in zip(tt.ticker, tt.share_shuffles_below)], fontsize=7)
    ax.set_xlabel('maximum drawdown (log)'); ax.set_xlim(0.2, 4.3); ax.set_xticks([0.5, 1, 1.5, 2])
    ax.legend(loc='lower right', fontsize=7, handlelength=1.0, borderaxespad=0.1)
    panel_letter(ax, 'c', dx=-0.45)
    # Shows: Drawdowns as pools: (a) SPY log price, running high and shaded pools, deepest 0.80 log (55%); (b) re-stacked drawdown vessel; (c) actual maximum drawdown vs 1000 random orders per fund, SPY above 80% of orders.
    # Methods:
    # 1. Daily log returns of each fund, 23 Dec 1998 to 23 Dec 2026; log price = running sum; drawdown = running high minus log price.
    # 2. (a) SPY's log price and running high; the area between them shaded.
    # 3. (b) SPY's daily drawdowns sorted from zero to the largest, drawn as half-widths on both sides of an axis at the height of their rank.
    # 4. (c) Maximum drawdown of the actual order and of 1000 random permutations of the same returns (seed 0); bars: 2.5th-97.5th percentiles; label: share of permutations below the actual value.
    fig.savefig(out / 'fig_pools.png')
    return fig


if __name__ == '__main__':
    main()
