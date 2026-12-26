"""Section 4.2, Figure 4 and Table 3: up and down vessels of the ten funds.

Each day's disc is colored by the sign of its log return: green for r >= 0 (up), red for r < 0 (down).
Splitting the vessel at zero gives an up vessel and a down vessel; their heights are the shares of up
and down days, and their volumes are the realized semivariances (Barndorff-Nielsen, Kinnebrock and
Shephard 2010), which add up to the realized variance: sum r^2 = sum_{r>=0} r^2 + sum_{r<0} r^2.

For each fund over the full sample: days, days with r = 0 exactly, share of up days, share of the realized
variance on down days, mean up and down move (per cent), Gini coefficient of r^2 within each vessel, and
the share of down days among the most volatile 1% of days.

Writes signed.csv, table_signed.tex (rows of the table) and fig_signed.png.
Reads log_returns.csv from the data folder.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns, gini, set_style, panel_letter

GRN, GRN_L, RED, RED_L = '#1b7837', '#d9f0d3', '#b2182b', '#f4a582'


def main():
    data, out = parse_args(__doc__)
    lr = load_returns(data)
    rows = []
    for f in lr.columns:
        r = lr[f].dropna().values; up = r >= 0; s2 = r ** 2
        k = int(np.ceil(0.01 * len(r))); top = np.argsort(s2, kind='stable')[-k:]
        rows.append(dict(fund=f, n=len(r), zero_days=int((r == 0).sum()), up_share=up.mean(),
                         down_rv_share=s2[~up].sum() / s2.sum(), mean_up_pct=100 * r[up].mean(),
                         mean_down_pct=100 * r[~up].mean(), gini_up=gini(s2[up]), gini_down=gini(s2[~up]),
                         top1_down_share=(~up[top]).mean()))
    T = pd.DataFrame(rows)
    T.round(4).to_csv(out / 'signed.csv', index=False)
    print(T.round(3).to_string(index=False))
    with open(out / 'table_signed.tex', 'w') as fh:
        for _, x in T.iterrows():
            fh.write(f"{x.fund} & ${100 * x.up_share:.1f}$ & ${100 * (1 - x.up_share):.1f}$ & ${100 * x.down_rv_share:.1f}$ & "
                     f"${x.mean_up_pct:.2f}$ & ${x.mean_down_pct:.2f}$ & ${x.gini_up:.2f}$ & ${x.gini_down:.2f}$ & "
                     f"${100 * x.top1_down_share:.0f}$ & ${x.zero_days}$\\\\\n".replace('-', '$-$').replace('$$-$', '$-'))

    plt = set_style()
    # Shows: Up and down vessels: (a) SPY's up vessel (r >= 0) and down vessel (r < 0), half-width |r| against rank, heights 0.545 and 0.455; (b) share of down days (45-47%) against share of realized variance on down days (50-53%) for each fund.
    # Methods:
    # 1. Daily log returns of SPY and the nine sector SPDRs, 23 December 1998 to 23 December 2026.
    # 2. Each day is green if r >= 0 and red if r < 0; realized variance is the sum of r^2, split at zero into its up and down parts.
    # 3. (a) SPY's discs of each colour re-stacked from calmest to wildest, each disc of thickness 1/n, so that each vessel's height is its share of days; drawn to the 99th percentile of |r| in each.
    # 4. (b) For each fund, the share of down days and the share of the realized variance on down days.
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), layout='constrained', gridspec_kw=dict(width_ratios=[1.2, 1]))
    r = lr['SPY'].dropna().values; n = len(r); up = r >= 0
    for pos, col, fc, x0 in ((True, GRN, GRN_L, 0.0), (False, RED, RED_L, 8.0)):
        v = np.sort(np.abs(r[up if pos else ~up])) * 100
        y = np.arange(1, len(v) + 1) / n
        keep = v <= np.quantile(v, 0.99)
        a.fill_betweenx(y[keep], x0 - v[keep], x0 + v[keep], facecolor=fc, lw=0.2, hatch=None if pos else '////', edgecolor=col if not pos else fc)
        a.plot(x0 - v[keep], y[keep], color=col, lw=0.8); a.plot(x0 + v[keep], y[keep], color=col, lw=0.8)
        vol = np.sum((r[up if pos else ~up]) ** 2) / np.sum(r ** 2)
        a.text(x0, len(v) / n + 0.05, f"{'up' if pos else 'down'} days: {len(v) / n:.1%}\nshare of variance {vol:.1%}",
               ha='center', va='bottom', fontsize=7, color=col)
    a.set_xlim(-4.2, 12.2); a.set_ylim(0, 0.7); a.set_xticks([-3, 0, 3, 5, 8, 11]); a.set_xticklabels(['3', '0', '3', '3', '0', '3'])
    a.set_xlabel('half-width |r| (%), up vessel (left) and down vessel (right)'); a.set_ylabel('cumulative share of days')
    a.set_title('SPY split at zero', fontsize=8)
    T2 = T.iloc[::-1].reset_index(drop=True); yy = np.arange(len(T2))
    b.axvline(50, color='#bdbdbd', lw=0.8, zorder=0)
    for i, x in T2.iterrows():
        b.plot([100 * (1 - x.up_share), 100 * x.down_rv_share], [i, i], color='#bdbdbd', lw=1, zorder=1)
    b.scatter(100 * (1 - T2.up_share), yy, s=22, facecolor='white', edgecolor=RED, zorder=2, label='share of days')
    b.scatter(100 * T2.down_rv_share, yy, s=22, color=RED, zorder=3, label='share of realized variance')
    b.set_yticks(yy); b.set_yticklabels(T2.fund); b.set_xlabel('down days (%)'); b.set_xlim(43.5, 54.5)
    b.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncols=2, fontsize=7, frameon=False)
    b.set_title('down days: share of days and of variance', fontsize=8)
    panel_letter(a, 'a'); panel_letter(b, 'b', dx=-0.2)
    fig.savefig(out / 'fig_signed.png')
    return fig


if __name__ == '__main__':
    main()
