"""Section 4.1: variance vessels and Lorenz curves of squared returns (Figure 3; Table 2, left columns).

Writes lorenz_variance.csv and fig_variance_vessels.png.
"""
import numpy as np
import pandas as pd
from scipy import stats

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import (parse_args, load_returns, gini, topshare, trapezoid, set_style,
                    panel_letter, FOC, GREY)


def gaussian_baseline():
    """Exact Lorenz statistics of squared Gaussian returns: r^2/sigma^2 ~ chi2_1.

    Top-q share = P(chi2_3 > c_q), c_q the upper-q quantile of chi2_1; Gini = 2/pi.
    """
    g_top = {q: stats.chi2.sf(stats.chi2.isf(q, 1), 3) for q in (0.01, 0.05, 0.10)}
    p = np.linspace(0, 1, 400001)[1:-1]
    Q = stats.chi2.ppf(p, 1)
    Lg = np.r_[0, 1 - stats.chi2.sf(Q, 3), 1]
    pp = np.r_[0, p, 1]
    g_gini = 1 - 2 * trapezoid(Lg, pp)
    return g_gini, g_top


def main():
    data, out = parse_args(__doc__)
    lr = load_returns(data)
    T = list(lr.columns)
    n = len(lr)

    lor = pd.DataFrame([dict(ticker=t, gini_r2=gini(lr[t].values ** 2),
                             top1=topshare(lr[t].values ** 2, .01), top5=topshare(lr[t].values ** 2, .05),
                             top10=topshare(lr[t].values ** 2, .10)) for t in T])
    g_gini, g_top = gaussian_baseline()
    print('Gaussian baseline: gini=%.4f top1=%.4f top5=%.4f top10=%.4f'
          % (g_gini, g_top[0.01], g_top[0.05], g_top[0.10]))
    print(lor.round(4).to_string(index=False))
    lor.assign(gauss_gini=g_gini, gauss_top1=g_top[0.01], gauss_top5=g_top[0.05],
               gauss_top10=g_top[0.10]).to_csv(out / 'lorenz_variance.csv', index=False, float_format='%.4f')

    # ---- Figure: variance vessels
    plt = set_style()
    r = np.sort(np.abs(lr['SPY'].values)) * 100
    h = (np.arange(1, n + 1) - 0.5) / n
    sig = np.sqrt(np.mean((lr['SPY'].values * 100) ** 2))
    gq = sig * np.sqrt(stats.chi2.ppf(h, 1))
    q = np.logspace(-3, 0, 300)
    yg = stats.chi2.sf(stats.chi2.isf(q, 1), 3)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), layout='constrained')
    ax = axs[0]
    ax.fill_betweenx(h, -r, r, color='#dce6f2', lw=0)
    ax.plot(r, h, color=FOC['SPY'], lw=1); ax.plot(-r, h, color=FOC['SPY'], lw=1)
    ax.plot(gq, h, '--', color='#4a7ab5', lw=1); ax.plot(-gq, h, '--', color='#4a7ab5', lw=1)
    ax.axvline(sig, color='#6B6B6B', ls=':', lw=0.9); ax.axvline(-sig, color='#6B6B6B', ls=':', lw=0.9)
    ax.set_xlim(-14.8, 14.8); ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel('Half-width: |daily return| (%)'); ax.set_ylabel('Rank of day (calmest = 0)')
    ax.text(4.6, 0.55, 'SPY', color=FOC['SPY'])
    ax.text(2.3, 0.30, 'Gaussian,\nsame variance', color='#3d6a9f', fontsize=7)
    ax.text(sig + 0.3, 0.06, 'cylinder', color='#6B6B6B', fontsize=7)
    panel_letter(ax, 'a')

    ax = axs[1]
    ycur = {}
    for t in T:
        s = np.sort(lr[t].values ** 2)[::-1]
        c = np.cumsum(s) / s.sum()
        y = c[np.maximum(np.round(q * n).astype(int) - 1, 0)]
        ycur[t] = y
        ax.plot(q, y, color=FOC.get(t, GREY), lw=1.4 if t in FOC else 0.8, zorder=3 if t in FOC else 2)
    ax.plot(q, yg, '--', color='#4a7ab5', lw=1.2); ax.plot(q, q, ':', color='#6B6B6B', lw=0.9)
    ax.set_xscale('log'); ax.set_xticks([1e-3, 1e-2, 1e-1, 1]); ax.set_xticklabels(['0.1%', '1%', '10%', '100%'])
    ax.set_ylim(0, 1.03); ax.set_xlim(9e-4, 1.1)
    ax.set_xlabel('Most volatile fraction of days'); ax.set_ylabel('Share of total variance')
    ax.yaxis.grid(True, color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)

    def yat(t, x):
        return np.interp(np.log(x), np.log(q), ycur[t])
    ax.annotate('XLF', xy=(0.004, yat('XLF', 0.004)), xytext=(0.0013, 0.42), color=FOC['XLF'],
                arrowprops=dict(arrowstyle='-', color=FOC['XLF'], lw=0.6))
    ax.annotate('SPY', xy=(0.06, yat('SPY', 0.06)), xytext=(0.12, 0.38), color=FOC['SPY'],
                arrowprops=dict(arrowstyle='-', color=FOC['SPY'], lw=0.6))
    ax.text(0.025, 0.09, 'Gaussian', color='#3d6a9f', fontsize=7)
    ax.text(0.15, 0.04, 'equal days', color='#6B6B6B', fontsize=7)
    ax.text(0.0012, 0.66, 'grey: eight other\nsector funds', color='#6B6B6B', fontsize=7)
    panel_letter(ax, 'b')
    fig.savefig(out / 'fig_variance_vessels.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
