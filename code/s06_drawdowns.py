"""Section 8: drawdown episodes and the hazard of drawdown depth (Figure 25, fig_drawdowns).

Writes drawdown_episodes.csv, drawdown_hazard.csv and fig_drawdowns.png.
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import parse_args, load_prices, all_drawdowns, set_style, panel_letter, BLUE, ORG


def main():
    data, out = parse_args(__doc__)
    adj = load_prices(data)
    T = list(adj.columns)

    ed = all_drawdowns(adj)
    ed.to_csv(out / 'drawdown_episodes.csv', index=False, float_format='%.5f')
    print('episodes total', len(ed), ' with depth>=1%:', int((ed.depth >= 0.01).sum()))
    for th in (0.01, 0.05, 0.10, 0.20, 0.30, 0.50):
        print('depth>=%.0f%%: %d' % (th * 100, int((ed.depth >= th).sum())),
              ed[ed.depth >= th].groupby('ticker').size().reindex(T, fill_value=0).to_dict() if th >= 0.2 else '')

    d = ed.loc[ed.depth >= 0.01, 'depth'].values
    # empirical hazard of stopping, per unit depth: bins 1% wide to 20%, 5% wide to 60%
    edges = np.r_[np.arange(0.01, 0.20, 0.01), np.arange(0.20, 0.61, 0.05)]
    hz = []
    for a, b in zip(edges[:-1], edges[1:]):
        at = np.sum(d >= a); end = np.sum((d >= a) & (d < b))
        if at > 0:
            hz.append(dict(lo=a, hi=b, at_risk=at, ended=end, hazard=end / at / (b - a)))
    hz = pd.DataFrame(hz)
    hz['h_times_mid'] = hz.hazard * (hz.lo + hz.hi) / 2   # constant for a Pareto law
    hz.to_csv(out / 'drawdown_hazard.csv', index=False, float_format='%.5f')
    print(hz.round(3).to_string(index=False))

    # maximum-likelihood fits to depth >= 1%: exponential of the excess over 1%, Pareto with minimum 1%
    x = d - 0.01
    dd_lam = 1 / x.mean()
    dd_al = len(d) / np.sum(np.log(d / 0.01))
    ll_exp = np.sum(np.log(dd_lam) - dd_lam * x)
    ll_par = np.sum(np.log(dd_al) + dd_al * np.log(0.01) - (dd_al + 1) * np.log(d))
    print('exponential rate %.2f, loglik %.1f; Pareto index %.3f, loglik %.1f' % (dd_lam, ll_exp, dd_al, ll_par))

    # ---- Figure: drawdowns
    plt = set_style()
    from matplotlib.lines import Line2D
    mid = (hz.lo + hz.hi) / 2; w = hz.hi - hz.lo
    p_ = hz.ended / hz.at_risk
    se = np.sqrt(p_ * (1 - p_) / hz.at_risk) / w
    ok = hz.ended > 0
    xx = np.linspace(0.01, 0.6, 200)
    dd = np.sort(d); S = 1 - np.arange(len(dd)) / len(dd)
    hh2 = [Line2D([], [], marker='o', color='#1a1a1a', ls='none', ms=3, label='data'),
           Line2D([], [], color=BLUE, ls='--', lw=1.2, label='exponential fit'),
           Line2D([], [], color=ORG, lw=1.4, label='Pareto fit')]

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), layout='constrained')
    ax = axs[0]
    ax.errorbar(mid[ok] * 100, hz.hazard[ok], yerr=se[ok], fmt='o', ms=3, color='#1a1a1a', lw=0.8, capsize=0)
    ax.plot(xx * 100, np.full_like(xx, dd_lam), '--', color=BLUE, lw=1.2); ax.plot(xx * 100, dd_al / xx, color=ORG, lw=1.4)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks([1, 2, 5, 10, 20, 50]); ax.set_xticklabels(['1', '2', '5', '10', '20', '50'])
    ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(['1', '2', '5', '10', '20', '50']); ax.set_ylim(1, 90)
    ax.set_xlabel('Drawdown depth (%)'); ax.set_ylabel('Hazard of stopping (per unit depth)')
    ax.text(25, 26, 'exponential:\nconstant', color='#3d6a9f', fontsize=7)
    ax.text(1.15, 1.5, 'Pareto: falls as 1/depth', color='#9c4115', fontsize=7)
    ax.margins(0.04); panel_letter(ax, 'a')
    ax = axs[1]
    ax.plot(dd * 100, S, 'o', ms=2, mfc='none', mec='#1a1a1a', mew=0.5, ls='none')
    xe2 = np.linspace(0.01, 0.01 + np.log(1 / 5e-4) / dd_lam, 200)
    ax.plot(xe2 * 100, np.exp(-dd_lam * (xe2 - 0.01)), '--', color=BLUE, lw=1.2)
    ax.plot(xx * 100, (0.01 / xx) ** dd_al, color=ORG, lw=1.4)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xticks([1, 2, 5, 10, 20, 50]); ax.set_xticklabels(['1', '2', '5', '10', '20', '50'])
    ax.set_ylim(5e-4, 1.4); ax.set_yticks([1e-3, 1e-2, 1e-1, 1]); ax.set_yticklabels(['$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '1'])
    ax.set_xlabel('Drawdown depth (%)'); ax.set_ylabel('Share of episodes deeper')
    ax.text(1.05, 1.3e-3, f'n = {len(d)} episodes\nof at least 1%,\nten funds pooled', color='#6B6B6B', fontsize=7)
    panel_letter(ax, 'b')
    fig.legend(handles=hh2, loc='outside lower center', ncols=3, fontsize=7)
    fig.savefig(out / 'fig_drawdowns.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
