"""Section 4.2: Hill tail indices and running excess kurtosis (Figure 3; Table 2, tail-index column).

Writes hill_tail_index.csv, running_kurtosis.csv and fig_tails_kurtosis.png.
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import parse_args, load_returns, hill, set_style, panel_letter, FOC, GREY


def run_kurt(r):
    """Excess kurtosis of all returns up to each date (expanding window)."""
    r = np.asarray(r)
    k = np.arange(1, len(r) + 1)
    m1 = np.cumsum(r) / k; m2 = np.cumsum(r ** 2) / k; m3 = np.cumsum(r ** 3) / k; m4 = np.cumsum(r ** 4) / k
    mu4 = m4 - 4 * m1 * m3 + 6 * m1 ** 2 * m2 - 3 * m1 ** 4
    var = m2 - m1 ** 2
    with np.errstate(divide='ignore', invalid='ignore'):
        return mu4 / var ** 2 - 3


def main():
    data, out = parse_args(__doc__)
    lr = load_returns(data)
    T = list(lr.columns)
    n = len(lr)

    # Hill estimator on |r| (zero returns dropped) at 2.5%, 5% and 10% of days; both tails at 5%.
    H = []
    for t in T:
        a = np.abs(lr[t].values); a = a[a > 0]
        d = dict(ticker=t)
        for frac, lab in ((0.025, '0.025'), (0.05, '0.05'), (0.10, '0.10')):
            k = int(round(frac * len(a)))
            al = hill(a, k)
            d[f'alpha_{lab}'] = al; d[f'k_{lab}'] = k; d[f'se_{lab}'] = al / np.sqrt(k)
        for side, v in (('left', -lr[t].values), ('right', lr[t].values)):
            d[f'alpha_{side}'] = hill(v[v > 0], int(round(0.05 * n)))
        H.append(d)
    hill_df = pd.DataFrame(H)
    hill_df.to_csv(out / 'hill_tail_index.csv', index=False, float_format='%.4f')
    print(hill_df[['ticker', 'k_0.05', 'alpha_0.025', 'alpha_0.05', 'se_0.05', 'alpha_0.10',
                   'alpha_left', 'alpha_right']].round(3).to_string(index=False))

    rk = pd.DataFrame({t: run_kurt(lr[t].values) for t in T}, index=lr.index)
    rk.to_csv(out / 'running_kurtosis.csv', float_format='%.4f')

    # ---- Figure: tails and kurtosis
    plt = set_style()
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    hd = hill_df.sort_values('alpha_0.05').reset_index(drop=True)
    y = np.arange(len(hd))
    hl = [Line2D([], [], marker='o', color='#4d4d4d', ms=4, lw=1, label='top 5%, 95% interval'),
          Line2D([], [], marker='^', mfc='white', mec='#4d4d4d', ls='none', ms=3.5, label='top 2.5%'),
          Line2D([], [], marker='v', mfc='white', mec='#4d4d4d', ls='none', ms=3.5, label='top 10%')]
    rkp = rk.iloc[251:]

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]
    for i, row in hd.iterrows():
        col = FOC.get(row.ticker, '#4d4d4d')
        ax.errorbar(row['alpha_0.05'], i, xerr=1.96 * row['se_0.05'], fmt='o', color=col, ms=4, lw=1, capsize=0, zorder=3)
        ax.plot(row['alpha_0.025'], i, marker='^', ms=3.5, mfc='white', mec=col, ls='none', zorder=2)
        ax.plot(row['alpha_0.10'], i, marker='v', ms=3.5, mfc='white', mec=col, ls='none', zorder=2)
    ax.set_yticks(y); ax.set_yticklabels(hd.ticker)
    for lab in ax.get_yticklabels():
        if lab.get_text() in FOC:
            lab.set_color(FOC[lab.get_text()])
    for xv in (2, 4):
        ax.axvline(xv, color='#6B6B6B', ls=':', lw=0.9)
    ax.set_xlim(1.6, 4.6); ax.set_ylim(-0.7, len(hd) + 1.4); ax.set_xlabel('Tail index (Hill)')
    ax.text(2.05, len(hd) + 0.5, 'variance\nfinite', color='#6B6B6B', fontsize=7, va='center')
    ax.text(4.05, len(hd) + 0.5, 'kurtosis\nfinite', color='#6B6B6B', fontsize=7, va='center')
    ax.legend(handles=hl, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncols=3, fontsize=7,
              handletextpad=0.2, columnspacing=0.8, borderaxespad=0)
    panel_letter(ax, 'a', dx=-0.22)

    ax = axs[1]
    for t in T:
        ax.plot(rkp.index, rkp[t], color=FOC.get(t, GREY), lw=1.3 if t in FOC else 0.7, zorder=3 if t in FOC else 2)
    ax.set_ylabel('Excess kurtosis to date'); ax.set_xlabel('Date'); ax.margins(x=0.02)
    ax.xaxis.set_major_locator(mdates.YearLocator(5)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.yaxis.grid(True, color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.text(rkp.index[-1], rkp['XLF'].iloc[-1] + 0.4, 'XLF', color=FOC['XLF'], ha='right', va='bottom')
    d0 = pd.Timestamp('2015-06-01')
    ax.annotate('SPY', xy=(d0, np.interp(d0.value, rkp.index.astype('int64'), rkp['SPY'])),
                xytext=(pd.Timestamp('2013-06-01'), 2.6), color=FOC['SPY'],
                arrowprops=dict(arrowstyle='-', color=FOC['SPY'], lw=0.6))
    ax.text(pd.Timestamp('2000-06-01'), 12.6, 'grey: eight other\nsector funds', color='#6B6B6B', fontsize=7)
    panel_letter(ax, 'b')
    fig.savefig(out / 'fig_tails_kurtosis.png')
    plt.close(fig)


if __name__ == '__main__':
    main()
