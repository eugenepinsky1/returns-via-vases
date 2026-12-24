"""Section 9: vessels across sectors (Figure 11, fig_sectors), Lorenz-curve distances and
sector correlations on calm and volatile days.

Writes lorenz_distance.csv, sector_correlation.csv and fig_sectors.png.
Needs lorenz_variance.csv (s02) and kylix_fit.csv (s05) in --out.
"""
import numpy as np
import pandas as pd
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import parse_args, load_returns, trapezoid, set_style, panel_letter, FOC, BLUE


def mean_pair_corr(df):
    c = df.corr().values
    iu = np.triu_indices_from(c, 1)
    return c[iu].mean()


def main():
    data, out = parse_args(__doc__)
    lr = load_returns(data)
    T = list(lr.columns)
    n = len(lr)

    # distance between two funds' Lorenz curves of squared returns = area between them
    grid = np.linspace(0, 1, 1001)
    Lc = {}
    for t in T:
        s = np.sort(lr[t].values ** 2)
        c = np.r_[0, np.cumsum(s) / s.sum()]
        Lc[t] = np.interp(grid, np.linspace(0, 1, len(c)), c)
    Dm = np.array([[trapezoid(np.abs(Lc[a] - Lc[b]), grid) for b in T] for a in T])
    pd.DataFrame(Dm, index=T, columns=T).to_csv(out / 'lorenz_distance.csv', float_format='%.5f')
    Z = hierarchy.linkage(squareform(Dm, checks=False), method='average')
    print('dendrogram order:', hierarchy.dendrogram(Z, labels=T, no_plot=True)['ivl'])

    # sector correlations by SPY's volatility on the day (selection by SPY's own return
    # raises the measured correlation on those days somewhat)
    sec = [t for t in T if t != 'SPY']
    R = lr[sec]; a = np.abs(lr['SPY'])
    q99 = a.quantile(0.99); q90 = a.quantile(0.90)
    corr = pd.DataFrame([
        dict(days='all', mean_pair_corr=mean_pair_corr(R), spy_var_over_mean_sector_var=lr['SPY'].var() / R.var().mean()),
        dict(days='SPY |r| below 90th pct', mean_pair_corr=mean_pair_corr(R[a < q90]),
             spy_var_over_mean_sector_var=lr['SPY'][a < q90].var() / R[a < q90].var().mean()),
        dict(days='SPY |r| top 10%', mean_pair_corr=mean_pair_corr(R[a >= q90]),
             spy_var_over_mean_sector_var=lr['SPY'][a >= q90].var() / R[a >= q90].var().mean()),
        dict(days='SPY |r| top 1%', mean_pair_corr=mean_pair_corr(R[a >= q99]),
             spy_var_over_mean_sector_var=lr['SPY'][a >= q99].var() / R[a >= q99].var().mean())])
    corr.to_csv(out / 'sector_correlation.csv', index=False, float_format='%.4f')
    print(corr.round(3).to_string(index=False))

    # ---- Figure 11
    plt = set_style()
    L_ = pd.read_csv(out / 'lorenz_variance.csv').set_index('ticker')
    ky = pd.read_csv(out / 'kylix_fit.csv')
    ordG = list(L_.gini_r2.sort_values().index)
    hgt = (np.arange(1, n + 1) - 0.5) / n
    keep = hgt <= 0.99
    kk = np.linspace(-0.6, 0.4, 200)                       # generalized Pareto shape
    t3g = (1 - kk) / (3 + kk); t4g = (1 - kk) * (2 - kk) / ((3 + kk) * (4 + kk))

    fig = plt.figure(figsize=(7.2, 5.6), layout='constrained')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[0, :])
    for j, t in enumerate(ordG):
        r_ = np.sort(np.abs(lr[t].values)); r_ = r_ / np.sqrt(np.mean(r_ ** 2)); r_ = r_[keep]; hh_ = hgt[keep]; x0 = j * 7.5
        col = FOC.get(t, '#7a7a7a')
        ax.fill_betweenx(hh_, x0 - r_, x0 + r_, color='#dce6f2' if t not in FOC else ('#e8e8e8' if t == 'SPY' else '#f6dccd'), lw=0)
        ax.plot(x0 + r_, hh_, color=col, lw=0.8); ax.plot(x0 - r_, hh_, color=col, lw=0.8)
        ax.plot([x0 - r_[-1], x0 + r_[-1]], [hh_[-1]] * 2, color=col, lw=0.8)
        ax.text(x0, -0.1, t, ha='center', va='top', color=col if t in FOC else '#1a1a1a', fontsize=8)
        ax.text(x0, -0.2, f'{L_.loc[t, "gini_r2"]:.2f}', ha='center', va='top', color='#6B6B6B', fontsize=7)
    ax.text(-4.4, -0.2, 'Gini', ha='right', va='top', color='#6B6B6B', fontsize=7)
    ax.set_xlim(-6.5, 9 * 7.5 + 5); ax.set_ylim(-0.02, 1.02); ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
    ax.set_ylabel('Rank of day'); panel_letter(ax, 'a', dx=-0.06)
    ax.plot([-5.5, -3.5], [0.9, 0.9], color='#1a1a1a', lw=1.2); ax.text(-5.5, 0.93, '2 RMS', color='#6B6B6B', fontsize=7)

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t3g, t4g, color='#9a9a9a', lw=1); ax.plot(1 / 3, 1 / 6, marker='*', ms=8, color=BLUE, ls='none')
    ax.text(1 / 3 + 0.004, 1 / 6 - 0.006, 'exponential', color='#3d6a9f', fontsize=7)
    ax.text(0.405, 0.207, 'generalized\nPareto', color='#6B6B6B', fontsize=7)
    for _, rw in ky.iterrows():
        ax.plot(rw.tau3, rw.tau4, 'o', ms=4, color=FOC.get(rw.ticker, '#4d4d4d'))
    # label positions chosen for this data; move them if the points move
    pos = {'SPY': (0.372, 0.214, 'left'), 'XLF': (0.414, 0.266, 'right'), 'XLK': (0.362, 0.201, 'left'),
           'XLU': (0.335, 0.211, 'right'), 'XLI': (0.350, 0.205, 'left'), 'XLY': (0.348, 0.189, 'left')}
    for t, (x_, y_, ha) in pos.items():
        ax.text(x_, y_, t, color=FOC.get(t, '#1a1a1a'), fontsize=7, ha=ha)
    ax.annotate('XLB, XLE,\nXLP, XLV', xy=(0.330, 0.190), xytext=(0.312, 0.172), fontsize=7, color='#1a1a1a',
                arrowprops=dict(arrowstyle='-', color='#6B6B6B', lw=0.6))
    ax.set_xlim(0.31, 0.44); ax.set_ylim(0.155, 0.28)
    ax.set_xlabel('L-skewness $\\tau_3$ of |r|'); ax.set_ylabel('L-kurtosis $\\tau_4$ of |r|')
    ax.grid(True, color='#eeeeee', lw=0.5); ax.set_axisbelow(True); panel_letter(ax, 'b')

    ax = fig.add_subplot(gs[1, 1])
    hierarchy.dendrogram(Z, labels=T, ax=ax, color_threshold=0, above_threshold_color='#4d4d4d',
                         leaf_font_size=7, orientation='top')
    for lab in ax.get_xticklabels():
        if lab.get_text() in FOC:
            lab.set_color(FOC[lab.get_text()])
    ax.set_ylabel('Distance between\nLorenz curves'); ax.tick_params(axis='x', length=0); ax.spines['bottom'].set_visible(False)
    panel_letter(ax, 'c')
    fig.savefig(out / 'fig_sectors.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
