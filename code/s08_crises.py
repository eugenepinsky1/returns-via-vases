"""Section 11: vessels around market crises (Figure 30, fig_events; Table 12).

Episodes = SPY drawdowns (total return, high to next new high) of 15% or more.
Writes event_windows.csv, rolling_gini.csv, fig_events.png and table5_events.tex.
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import (parse_args, load_returns, load_prices, all_drawdowns, gini, set_style,
                    panel_letter, FOC, GREY, BLUE)

THRESHOLD = 0.15
NAMES = {'2000-03': 'End of technology bubble', '2007-10': 'Financial crisis', '2018-09': 'Late 2018',
         '2020-02': 'COVID crash', '2022-01': 'Rate shock of 2022', '2025-02': 'Tariff shock of 2025'}
SHORT = {'2000-03': '2000-02', '2007-10': '2007-09', '2018-09': '2018', '2020-02': '2020',
         '2022-01': '2022', '2025-02': '2025'}


def main():
    data, out = parse_args(__doc__)
    lr = load_returns(data); adj = load_prices(data)
    T = list(lr.columns)

    ed = all_drawdowns(adj)
    spy = ed[(ed.ticker == 'SPY') & (ed.depth >= THRESHOLD)].copy()
    print(spy[['start_date', 'trough_date', 'depth', 'dur_down', 'recovered']].to_string(index=False))

    totvar = {t: np.sum(lr[t].values ** 2) for t in T}
    EV = []
    for _, e in spy.iterrows():
        p0 = pd.Timestamp(e.start_date); tr = pd.Timestamp(e.trough_date)
        dur = lr.loc[(lr.index > p0) & (lr.index <= tr)]          # returns from high to trough
        bef = lr.loc[lr.index <= p0].iloc[-252:]                    # 252 days before the high
        aft = lr.loc[lr.index > tr].iloc[:252]                      # 252 days after the trough
        for t in T:
            win = adj[t].loc[p0:tr]
            fdd = float((1 - win / win.cummax()).max())             # fund's drawdown within the episode
            EV.append(dict(episode=f'{p0:%Y-%m}', peak=p0.date(), trough=tr.date(), spy_depth=e.depth, days=len(dur),
                           ticker=t, fund_dd=fdd,
                           vol_before=np.sqrt(252) * bef[t].std(), vol_during=np.sqrt(252) * dur[t].std(),
                           vol_after=np.sqrt(252) * aft[t].std(),
                           gini_before=gini(bef[t].values ** 2), gini_during=gini(dur[t].values ** 2),
                           gini_after=gini(aft[t].values ** 2), var_share=np.sum(dur[t].values ** 2) / totvar[t]))
    ev = pd.DataFrame(EV)
    ev.to_csv(out / 'event_windows.csv', index=False, float_format='%.4f')

    rows = []
    for epi, g in ev.groupby('episode'):
        s = g[g.ticker == 'SPY'].iloc[0]
        rows.append(dict(episode=epi, peak=g.peak.iloc[0], trough=g.trough.iloc[0], days=g.days.iloc[0],
                         spy_depth=g.spy_depth.iloc[0],
                         deepest=g.loc[g.fund_dd.idxmax(), 'ticker'], deepest_dd=g.fund_dd.max(),
                         shallowest=g.loc[g.fund_dd.idxmin(), 'ticker'], shallowest_dd=g.fund_dd.min(),
                         top_share=g.loc[g.var_share.idxmax(), 'ticker'], top_share_val=g.var_share.max(),
                         spy_share=s.var_share, spy_vol_b=s.vol_before, spy_vol_d=s.vol_during, spy_vol_a=s.vol_after))
    summ = pd.DataFrame(rows)
    print(summ.round(3).to_string(index=False))

    # Gini of squared returns over the trailing 252 trading days
    roll = {}
    for t in T:
        x = lr[t].values ** 2
        roll[t] = pd.Series([gini(x[k - 252:k]) for k in range(252, len(x) + 1)], index=lr.index[251:])
    rg = pd.DataFrame(roll)
    rg.to_csv(out / 'rolling_gini.csv', float_format='%.4f')
    print(pd.DataFrame({'max': rg.max().round(3), 'date': rg.idxmax().dt.date}).to_string())

    # ---- Figure 30
    plt = set_style()
    import matplotlib.dates as mdates
    evs = ev[ev.ticker == 'SPY'].reset_index(drop=True)
    fig = plt.figure(figsize=(7.2, 5.6), layout='constrained')
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, :])
    for _, e in evs.iterrows():
        ax.axvspan(pd.Timestamp(e.peak), pd.Timestamp(e.trough), color='#eeeeee', lw=0, zorder=0)
    for t in T:
        ax.plot(rg.index, rg[t], color=FOC.get(t, GREY), lw=1.2 if t in FOC else 0.6, zorder=3 if t in FOC else 2)
    for _, e in evs.iterrows():
        mid_ = pd.Timestamp(e.peak) + (pd.Timestamp(e.trough) - pd.Timestamp(e.peak)) / 2
        ax.text(mid_, 0.935, SHORT.get(e.episode, e.episode), ha='center', color='#6B6B6B', fontsize=7)
    ax.axhline(2 / np.pi, color=BLUE, ls='--', lw=0.9)
    ax.text(pd.Timestamp('2010-06-01'), 2 / np.pi - 0.03, 'Gaussian (2/$\\pi$)', color='#3d6a9f', fontsize=7)
    ax.set_ylim(0.56, 0.96); ax.set_ylabel('Gini of squared returns,\ntrailing year'); ax.margins(x=0.01)
    ax.xaxis.set_major_locator(mdates.YearLocator(5)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
    ax.yaxis.grid(True, color='#e6e6e6', lw=0.6); ax.set_axisbelow(True)
    dS = pd.Timestamp('2025-09-02')
    ax.annotate('SPY', xy=(dS, rg['SPY'].asof(dS)), xytext=(pd.Timestamp('2022-09-01'), 0.875), color=FOC['SPY'],
                arrowprops=dict(arrowstyle='-', color=FOC['SPY'], lw=0.6))
    dF = pd.Timestamp('2011-12-01')
    ax.annotate('XLF', xy=(dF, rg['XLF'].asof(dF)), xytext=(pd.Timestamp('2012-09-01'), 0.875), color=FOC['XLF'],
                arrowprops=dict(arrowstyle='-', color=FOC['XLF'], lw=0.6))
    ax.text(rg.index[0], 0.89, 'grey: eight\nother sectors', color='#6B6B6B', fontsize=7, va='center')
    panel_letter(ax, 'a', dx=-0.08)
    for k, (epi, let) in enumerate([('2007-10', 'b'), ('2020-02', 'c')]):
        ax = fig.add_subplot(gs[1, k])
        e = evs[evs.episode == epi].iloc[0]; p0 = pd.Timestamp(e.peak); tr = pd.Timestamp(e.trough)
        wins = [('year before', lr.loc[lr.index <= p0, 'SPY'].iloc[-252:]),
                ('drawdown', lr.loc[(lr.index > p0) & (lr.index <= tr), 'SPY']),
                ('year after', lr.loc[lr.index > tr, 'SPY'].iloc[:252])]
        for j, (nm, rr) in enumerate(wins):
            r_ = np.sort(np.abs(rr.values)) * 100; hh_ = (np.arange(1, len(r_) + 1) - 0.5) / len(r_); x0 = [0, 22, 44][j]
            ax.fill_betweenx(hh_, x0 - r_, x0 + r_, color='#f6dccd' if nm == 'drawdown' else '#e8e8e8', lw=0)
            ax.plot(x0 + r_, hh_, color='#1a1a1a', lw=0.8); ax.plot(x0 - r_, hh_, color='#1a1a1a', lw=0.8)
            ax.text(x0, -0.08, nm, ha='center', va='top', fontsize=7)
            ax.text(x0, -0.17, f'vol {np.sqrt(252) * rr.std() * 100:.0f}%\nGini {gini(rr.values ** 2):.2f}',
                    ha='center', va='top', color='#6B6B6B', fontsize=7)
        ax.set_xlim(-11, 56); ax.set_ylim(-0.02, 1.02); ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
        ax.set_ylabel('Rank of day' if k == 0 else ''); ax.set_title(f'SPY, {p0:%b %Y} to {tr:%b %Y}', fontsize=8)
        ax.plot([-10, -5], [0.92, 0.92], color='#1a1a1a', lw=1.2); ax.text(-7.5, 0.95, '5%', ha='center', color='#6B6B6B', fontsize=7)
        panel_letter(ax, let)
    fig.savefig(out / 'fig_events.png')
    plt.close(fig)

    # ---- Table 12
    L = [r"\begin{table}[H]", r"\caption{Market episodes: SPY drawdowns (total return) of 15\% or more, from the high to the trough. For each: trading days from high to trough; SPY's depth; the deepest and shallowest drawdowns among the ten funds within the episode; SPY's annualized volatility in the 252 days before the high, from high to trough, and in the 252 days after the trough; and the fund for which the episode held the largest share of its total 1998--2026 variance.\label{tab:events}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\small", r"\begin{tabularx}{\fulllength}{Xlrrllrrrl}", r"\toprule",
         r" & & & \textbf{SPY} & & & \multicolumn{3}{c}{\textbf{SPY volatility (\%)}} & \textbf{Largest}\\",
         r"\cmidrule(lr){7-9}",
         r"\textbf{Episode} & \textbf{High to trough} & \textbf{Days} & \textbf{depth} & \textbf{Deepest} & \textbf{Shallowest} & \textbf{before} & \textbf{during} & \textbf{after} & \textbf{variance share}\\", r"\midrule"]
    for _, r in summ.iterrows():
        L.append(f"{NAMES.get(r.episode, r.episode)} & {pd.Timestamp(r.peak):%b %Y}--{pd.Timestamp(r.trough):%b %Y} & {int(r.days)} & {r.spy_depth * 100:.0f}\\% & {r.deepest} ({r.deepest_dd * 100:.0f}\\%) & {r.shallowest} ({r.shallowest_dd * 100:.0f}\\%) & {r.spy_vol_b * 100:.0f} & {r.spy_vol_d * 100:.0f} & {r.spy_vol_a * 100:.0f} & {r.top_share} ({r.top_share_val * 100:.0f}\\%)\\\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}", r"\end{table}"]
    (out / 'table5_events.tex').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
