"""Section 7: volatility clustering ratios against shuffled returns (Figure 10; Table 2).

Writes clustering_ratio.csv, fig_clustering.png and table2_shape.tex.
Table 2 also needs lorenz_variance.csv (s02) and hill_tail_index.csv (s03) in --out.
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import parse_args, load_returns, topshare, set_style, panel_letter, FOC, latex_num

SEED = 20261224
WINDOWS = {'month': 21, 'quarter': 63, 'year': 252}
N_SHUFFLES = 1000


def maxwin(x, m):
    """Largest share of the total in any window of m consecutive values, and its start."""
    c = np.r_[0, np.cumsum(x)]
    w = c[m:] - c[:-m]
    j = int(np.argmax(w))
    return w[j] / c[-1], j


def main():
    data, out = parse_args(__doc__)
    lr = load_returns(data)
    T = list(lr.columns)

    rng = np.random.default_rng(SEED)   # funds and windows in this order reproduce the paper exactly
    rows = []
    for t in T:
        x = lr[t].values ** 2
        for name, m in WINDOWS.items():
            C, j = maxwin(x, m)
            top = topshare(x, m / len(x))
            kap = C / top
            ks = np.empty(N_SHUFFLES)
            for b in range(0, N_SHUFFLES, 100):
                P = np.array([rng.permutation(x) for _ in range(100)])
                c = np.concatenate([np.zeros((100, 1)), np.cumsum(P, 1)], 1)
                w = (c[:, m:] - c[:, :-m]).max(1) / c[:, -1]
                ks[b:b + 100] = w / top
            rows.append(dict(ticker=t, window=name, m=m, C=C, top_share=top, kappa=kap,
                             start=lr.index[j].date(), end=lr.index[j + m - 1].date(),
                             kappa_shuf_mean=ks.mean(), kappa_shuf_lo=np.quantile(ks, .025),
                             kappa_shuf_hi=np.quantile(ks, .975), p_shuf=(1 + np.sum(ks >= kap)) / (N_SHUFFLES + 1)))
    clu = pd.DataFrame(rows)
    clu.to_csv(out / 'clustering_ratio.csv', index=False, float_format='%.4f')
    print(clu.round(3).to_string(index=False))

    # ---- Figure: clustering
    plt = set_style()
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    order = list(clu[clu.window == 'quarter'].sort_values('kappa').ticker)
    off = {'month': -0.22, 'quarter': 0, 'year': 0.22}
    mk = {'month': 'o', 'quarter': 's', 'year': 'D'}
    hh = [Line2D([], [], marker=mk[w], color='#4d4d4d', ls='none', ms=3.8, label=f'{w} ({WINDOWS[w]} d)') for w in WINDOWS] \
        + [Line2D([], [], color='#cfcfcf', lw=3, label='shuffled, 95%')]
    x = lr['SPY'].values ** 2
    cs = np.r_[0, np.cumsum(x)]
    m = 63
    share = (cs[m:] - cs[:-m]) / cs[-1]
    dates = lr.index[m - 1:]
    rr = clu[(clu.ticker == 'SPY') & (clu.window == 'quarter')].iloc[0]
    shufC = rr.kappa_shuf_mean * rr.top_share * 100

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0]
    for i, t in enumerate(order):
        for w in WINDOWS:
            r_ = clu[(clu.ticker == t) & (clu.window == w)].iloc[0]
            yy = i + off[w]
            ax.plot([r_.kappa_shuf_lo, r_.kappa_shuf_hi], [yy, yy], color='#cfcfcf', lw=3, solid_capstyle='butt', zorder=1)
            ax.plot(r_.kappa, yy, marker=mk[w], ms=3.8, color=FOC.get(t, '#4d4d4d'), ls='none', zorder=3)
    ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
    for lab in ax.get_yticklabels():
        if lab.get_text() in FOC:
            lab.set_color(FOC[lab.get_text()])
    ax.set_xlim(0, 0.75); ax.set_ylim(-0.6, len(order) - 0.4); ax.set_xlabel('Clustering ratio $\\kappa$')
    ax.xaxis.grid(True, color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    ax.legend(handles=hh, loc='upper center', bbox_to_anchor=(0.45, -0.2), ncols=2, fontsize=7,
              handletextpad=0.3, columnspacing=0.8, borderaxespad=0)
    panel_letter(ax, 'a', dx=-0.22)

    ax = axs[1]
    ax.plot(dates, share * 100, color=FOC['SPY'], lw=0.8)
    ax.axvspan(pd.Timestamp(rr.start), pd.Timestamp(rr.end), color='#f3d9c9', lw=0, zorder=0)
    ax.axhline(shufC, color='#4a7ab5', ls='--', lw=1)
    ax.text(pd.Timestamp('2012-09-01'), shufC + 0.35, 'shuffled maximum', color='#3d6a9f', fontsize=7)
    ax.text(pd.Timestamp(rr.end) + pd.Timedelta(days=150), rr.C * 100 - 0.6,
            f'{pd.Timestamp(rr.start):%b %Y}-{pd.Timestamp(rr.end):%b %Y}', color='#6B6B6B', fontsize=7, va='top')
    ax.set_ylabel('Share of total variance\nin 63-day window (%)'); ax.set_xlabel('Window end date'); ax.margins(x=0.02)
    ax.set_ylim(0, max(share) * 100 * 1.08)
    ax.xaxis.set_major_locator(mdates.YearLocator(5)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.yaxis.grid(True, color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    panel_letter(ax, 'b')
    fig.savefig(out / 'fig_clustering.png')
    plt.close(fig)

    # ---- Table 2: shape of the variance vessels
    L = pd.read_csv(out / 'lorenz_variance.csv'); Hh = pd.read_csv(out / 'hill_tail_index.csv')
    Hh['lo'] = Hh['alpha_0.05'] - 1.96 * Hh['se_0.05']; Hh['hi'] = Hh['alpha_0.05'] + 1.96 * Hh['se_0.05']
    piv = clu.pivot(index='ticker', columns='window', values='kappa')
    f2 = latex_num
    lines = [r"\begin{table}[H]",
             r"\caption{Shape of the variance vessels. Gini coefficient of squared returns and the share of total variance on the most volatile 1\% and 10\% of days (Gaussian returns: $0.64$, $0.08$ and $0.44$); Hill tail index of $|r|$ on the largest 5\% of days with its 95\% interval; clustering ratio $\kappa$ for windows of 21, 63 and 252 days (shuffled returns: means $0.10$--$0.16$; no shuffle of 1000 reached any value shown).\label{tab:shape}}",
             r"\begin{adjustwidth}{-\extralength}{0cm}",
             r"\begin{tabularx}{\fulllength}{lCCCcCCC}",
             r"\toprule",
             r"\textbf{Fund} & \textbf{Gini} & \textbf{Top 1\%} & \textbf{Top 10\%} & \textbf{Tail index (95\% interval)} & \textbf{$\kappa$, 21 d} & \textbf{$\kappa$, 63 d} & \textbf{$\kappa$, 252 d}\\",
             r"\midrule"]
    for t in T:
        l = L[L.ticker == t].iloc[0]; h = Hh[Hh.ticker == t].iloc[0]
        lines.append(f"{t} & {f2(l.gini_r2)} & {f2(l.top1)} & {f2(l.top10)} & {f2(h['alpha_0.05'])} ({h.lo:.2f}--{h.hi:.2f}) & {f2(piv.loc[t, 'month'])} & {f2(piv.loc[t, 'quarter'])} & {f2(piv.loc[t, 'year'])}\\\\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}", r"\end{table}"]
    (out / 'table2_shape.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
