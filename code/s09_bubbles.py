"""Section 11: LPPLS, power-law and exponential fits to three run-ups (Figure 21, fig_bubbles; Table 10).

Writes bubble_fits.csv, fig_bubbles.png and table6_bubbles.tex.
"""
import numpy as np
import pandas as pd
from scipy import optimize

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import parse_args, load_prices, set_style, panel_letter, BLUE, ORG

# search windows for each fund's peak; the run-up starts at the lowest close in the 3 years before it
BUB = {'XLK': ('1998-12-01', '2001-01-01'), 'XLF': ('2004-01-01', '2008-06-01'), 'XLE': ('2005-01-01', '2009-01-01')}


def lppls_lin(t, y, tc, m, w):
    """Least squares for A, B, C1, C2 of the LPPLS model at fixed (tc, m, w); returns SSE and coefficients."""
    dt = tc - t
    f = dt ** m
    X = np.column_stack([np.ones_like(t), f, f * np.cos(w * np.log(dt)), f * np.sin(w * np.log(dt))])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return np.sum(r ** 2), beta


def main():
    data, out = parse_args(__doc__)
    adj = load_prices(data)
    bres = []; bfit = {}
    for t, (a0, b0) in BUB.items():
        seg = adj[t].loc[a0:b0]; pk = seg.idxmax()
        pre = adj[t].loc[pk - pd.Timedelta(days=3 * 365):pk]; st = pre.idxmin(); w = adj[t].loc[st:pk]
        tt = ((w.index - w.index[0]).days / 365.25).values; y = np.log(w.values); t2 = tt[-1]; L = t2
        # grid search, then Nelder-Mead from the 8 best grid points; 0.1<=m<=0.9, 6<=w<=13,
        # tc between the peak and 15% of the window length after it
        grid = []
        for tc in np.linspace(t2 + 1 / 252, t2 + 0.15 * L, 30):
            for m in np.linspace(0.1, 0.9, 9):
                for om in np.linspace(6, 13, 15):
                    grid.append((lppls_lin(tt, y, tc, m, om)[0], tc, m, om))
        top = None
        for _, tc0, m0, om0 in sorted(grid)[:8]:
            def obj(p):
                tc, m, om = p
                if not (t2 < tc <= t2 + 0.15 * L and 0.1 <= m <= 0.9 and 6 <= om <= 13):
                    return 1e9
                return lppls_lin(tt, y, tc, m, om)[0]
            r = optimize.minimize(obj, [tc0, m0, om0], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-10, maxiter=4000))
            if top is None or r.fun < top.fun:
                top = r
        tc, m, om = top.x
        sse, beta = lppls_lin(tt, y, tc, m, om); sst = np.sum((y - y.mean()) ** 2)

        def pl(p):   # power law without oscillation
            tc_, m_ = p
            if not (t2 < tc_ <= t2 + 0.15 * L and 0.1 <= m_ <= 0.9):
                return 1e9
            dt = tc_ - tt; X = np.column_stack([np.ones_like(tt), dt ** m_])
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            return np.sum((y - X @ b) ** 2)
        rp = min((optimize.minimize(pl, [t2 + f * 0.15 * L, mm], method='Nelder-Mead') for f in (0.1, 0.5, 0.9) for mm in (0.3, 0.6)),
                 key=lambda r: r.fun)
        g, c0 = np.polyfit(tt, y, 1); sse_exp = np.sum((y - (c0 + g * tt)) ** 2)   # constant exponential growth
        nobs = len(y)
        bic = lambda s, k: nobs * np.log(s / nobs) + k * np.log(nobs)
        tc_date = w.index[0] + pd.Timedelta(days=tc * 365.25)
        bres.append(dict(ticker=t, start=st.date(), peak=pk.date(), n_days=nobs, runup_pct=100 * (w.iloc[-1] / w.iloc[0] - 1),
                         growth_per_yr=g, tc_date=tc_date.date(), tc_minus_peak_days=(tc_date - pk).days, m=m, omega=om, B=beta[1],
                         R2_lppls=1 - sse / sst, R2_powerlaw=1 - rp.fun / sst, R2_exp=1 - sse_exp / sst,
                         BIC_lppls=bic(sse, 7), BIC_powerlaw=bic(rp.fun, 4), BIC_exp=bic(sse_exp, 2)))
        dtg = tc - tt; f = dtg ** m
        bfit[t] = dict(dates=w.index, y=y, expfit=c0 + g * tt,
                       fit=beta[0] + beta[1] * f + beta[2] * f * np.cos(om * np.log(dtg)) + beta[3] * f * np.sin(om * np.log(dtg)))
    bb = pd.DataFrame(bres)
    bb.to_csv(out / 'bubble_fits.csv', index=False, float_format='%.4f')
    print(bb.round(3).T.to_string())

    # ---- Figure: bubbles
    plt = set_style()
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.7), layout='constrained')
    for ax, (t, let) in zip(axs, [('XLK', 'a'), ('XLF', 'b'), ('XLE', 'c')]):
        b = bfit[t]; rw = bb[bb.ticker == t].iloc[0]
        ax.plot(b['dates'], b['y'], color='#4d4d4d', lw=0.7)
        ax.plot(b['dates'], b['fit'], color=ORG, lw=1.4); ax.plot(b['dates'], b['expfit'], '--', color=BLUE, lw=1.0)
        tcd = pd.Timestamp(rw.tc_date); ax.axvline(tcd, color='#6B6B6B', ls=':', lw=0.9)
        ax.set_xlim(b['dates'][0] - pd.Timedelta(days=20), tcd + pd.Timedelta(days=40))
        ax.set_title(f'{t}: peak {pd.Timestamp(rw.peak):%d %b %Y}', fontsize=8)
        ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
        ax.text(0.03, 0.97, f'LPPLS $R^2$ {rw.R2_lppls:.2f}\nexponential $R^2$ {rw.R2_exp:.2f}\nm = {rw.m:.2f}, $\\omega$ = {rw.omega:.1f}',
                transform=ax.transAxes, va='top', fontsize=7, color='#1a1a1a')
        ax.text(tcd, ax.get_ylim()[0] + 0.04 * (ax.get_ylim()[1] - ax.get_ylim()[0]), ' $t_c$', color='#6B6B6B', fontsize=7)
        ax.margins(y=0.06); panel_letter(ax, let, dx=-0.2)
    axs[0].set_ylabel('ln adjusted price')
    hh3 = [Line2D([], [], color='#4d4d4d', lw=0.7, label='price'), Line2D([], [], color=ORG, lw=1.4, label='LPPLS fit'),
           Line2D([], [], color=BLUE, ls='--', lw=1.0, label='exponential fit'),
           Line2D([], [], color='#6B6B6B', ls=':', lw=0.9, label='critical time $t_c$')]
    fig.legend(handles=hh3, loc='outside lower center', ncols=4, fontsize=7)
    fig.savefig(out / 'fig_bubbles.png')
    plt.close(fig)

    # ---- Table 10
    L = [r"\begin{table}[H]", r"\caption{Three run-ups, from the lowest close in the three years before the peak (or the start of the data) to the peak: run-up, mean growth rate of the log price per year, fitted critical time $t_c$ and its distance after the peak in calendar days, LPPLS exponent $m$ and angular frequency $\omega$, and $R^2$ of the LPPLS, pure power-law and exponential fits. An asterisk marks a parameter on its search bound.\label{tab:bubbles}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\small", r"\begin{tabularx}{\fulllength}{lllrrlrrrCCC}", r"\toprule",
         r" & & & & & & \textbf{Days} & & & \multicolumn{3}{c}{\textbf{$R^2$}}\\", r"\cmidrule(lr){10-12}",
         r"\textbf{Fund} & \textbf{Start} & \textbf{Peak} & \textbf{Run-up} & \textbf{Growth} & \textbf{$t_c$} & \textbf{after peak} & \textbf{$m$} & \textbf{$\omega$} & \textbf{LPPLS} & \textbf{Power law} & \textbf{Exponential}\\", r"\midrule"]
    for _, r in bb.iterrows():
        mstr = f"{r.m:.2f}" + ('*' if (abs(r.m - 0.1) < 1e-3 or abs(r.m - 0.9) < 1e-3) else '')
        L.append(f"{r.ticker} & {pd.Timestamp(r.start):%d %b %Y} & {pd.Timestamp(r.peak):%d %b %Y} & {r.runup_pct:.0f}\\% & {r.growth_per_yr:.2f} & {pd.Timestamp(r.tc_date):%d %b %Y} & {int(r.tc_minus_peak_days)} & {mstr} & {r.omega:.1f} & {r.R2_lppls:.2f} & {r.R2_powerlaw:.2f} & {r.R2_exp:.2f}\\\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}", r"\end{table}"]
    (out / 'table6_bubbles.tex').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
