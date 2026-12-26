"""Sections 4.4 and 6: kylix fit (exponential bulk, Pareto rim), L-moments and three-slice
estimators of the tail index (Figure 19, fig_kylix; Table 10).

Writes kylix_fit.csv, fig_kylix.png and table4_kylix.tex.
"""
import warnings

import numpy as np
import pandas as pd
from scipy import optimize

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import parse_args, load_returns, lmom_ratios, set_style, panel_letter, FOC, BLUE, ORG, latex_num


def trunc_exp_mle(x, u):
    """Maximum-likelihood rate of an exponential law truncated to [0, u]."""
    xb = x.mean()
    f = lambda lam: 1 / lam - u / np.expm1(lam * u) - xb
    return optimize.brentq(f, 1e-6 / xb, 1e3 / xb)


def composite_cdf(xs, lam, u, a, pi):
    """CDF of the composite: truncated exponential below u (weight 1-pi), Pareto(u, a) above."""
    return np.where(xs < u, (1 - pi) * (-np.expm1(-lam * xs)) / (-np.expm1(-lam * u)),
                    (1 - pi) + pi * (1 - (u / np.maximum(xs, u)) ** a))


def three(x):
    """Three-slice estimators of a Pareto index from the quartiles (Pinsky and Wen 2025)."""
    Q1, M, Q3 = np.quantile(x, [.25, .5, .75])
    band = x[(x >= Q1) & (x <= Q3)].mean()
    c = (3 * Q1 - Q3) / 2
    b = (Q1 + Q3 - 2 * M) / (Q3 - Q1)
    simp = (Q1 + 4 * M + Q3) / 6
    return dict(band_exact=band / (band - c), trapezoid=(Q1 + Q3) / (2 * (Q3 - Q1)),
                simpson=simp / (simp - c), bowley=1 / (2 * b))


def main():
    data, out = parse_args(__doc__)
    lr = load_returns(data)
    T = list(lr.columns)
    warnings.filterwarnings('ignore', category=RuntimeWarning)

    rows = []
    for t in T:
        a_ = np.abs(lr[t].values); a_ = a_[a_ > 0]
        s = np.sort(a_); m = len(s); ecdf = np.arange(1, m + 1) / m
        best = None
        # threshold u chosen among the 50th to 99th percentiles to minimize the KS distance
        for qq in np.arange(0.50, 0.9901, 0.005):
            u = np.quantile(s, qq); lo = s[s < u]; hi = s[s >= u]; pi = len(hi) / m
            lam = trunc_exp_mle(lo, u); al = len(hi) / np.sum(np.log(hi / u))
            ks = np.max(np.abs(composite_cdf(s, lam, u, al, pi) - ecdf))
            if best is None or ks < best['ks']:
                best = dict(q_u=qq, u_pct=u * 100, bulk_mean_pct=100 / lam, alpha_tail=al, pi_tail=pi, ks=ks, n_tail=len(hi))
        lam0 = 1 / s.mean(); ks_exp = np.max(np.abs(-np.expm1(-lam0 * s) - ecdf))
        l_cv, t3, t4 = lmom_ratios(s)
        uu = best['u_pct'] / 100
        tw = three(s); tt = three(s[s >= uu])
        rows.append(dict(ticker=t, **best, ks_pure_exp=ks_exp, L_cv=l_cv, tau3=t3, tau4=t4,
                         **{f'whole_{k}': v for k, v in tw.items()}, **{f'tail_{k}': v for k, v in tt.items()}))
    ky = pd.DataFrame(rows)
    ky.to_csv(out / 'kylix_fit.csv', index=False, float_format='%.4f')
    print(ky[['ticker', 'q_u', 'u_pct', 'bulk_mean_pct', 'alpha_tail', 'n_tail', 'ks', 'ks_pure_exp', 'tau3', 'tau4']].round(3).to_string(index=False))
    print(ky[['ticker', 'whole_band_exact', 'whole_trapezoid', 'tail_band_exact', 'tail_trapezoid', 'tail_simpson', 'tail_bowley']].round(2).to_string(index=False))

    # ---- Figure: kylix
    plt = set_style()
    from matplotlib.lines import Line2D
    hh = [Line2D([], [], marker='o', mfc='none', mec='#4d4d4d', ls='none', ms=3, label='data'),
          Line2D([], [], color=BLUE, lw=1.4, label='exponential bulk'),
          Line2D([], [], color=ORG, lw=1.4, label='Pareto rim'),
          Line2D([], [], color='#6B6B6B', ls='--', lw=0.9, label='pure exponential')]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), layout='constrained', sharey=True)
    for ax, t, let in zip(axs, ['SPY', 'XLF'], 'ab'):
        k = ky[ky.ticker == t].iloc[0]
        s = np.sort(np.abs(lr[t].values)); s = s[s > 0]; m = len(s); S = 1 - np.arange(m) / m
        u = k.u_pct / 100; lam = 100 / k.bulk_mean_pct; al = k.alpha_tail; pi = k.pi_tail; ymin = 1 / m * 0.6
        sel = np.r_[np.arange(0, int((1 - pi) * m), 15), np.arange(int((1 - pi) * m), m)]
        ax.plot(s[sel] * 100, S[sel], 'o', ms=2, mfc='none', mec=FOC[t], mew=0.5, ls='none')
        xb = np.linspace(1e-4, u, 200); Sb = 1 - (1 - pi) * (-np.expm1(-lam * xb)) / (-np.expm1(-lam * u))
        ax.plot(xb * 100, Sb, color=BLUE, lw=1.4)
        xt = np.logspace(np.log10(u), np.log10(s.max() * 1.1), 100); ax.plot(xt * 100, pi * (u / xt) ** al, color=ORG, lw=1.4)
        lam0 = 1 / s.mean(); xe = np.linspace(1e-4, np.log(1 / ymin) / lam0, 300)
        ax.plot(xe * 100, np.exp(-lam0 * xe), '--', color='#6B6B6B', lw=0.9)
        ax.axvline(u * 100, color='#9a9a9a', ls=':', lw=0.8)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(ymin * 0.98, 1.3); ax.set_xlim(0.03, 30)
        ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(['0.1', '1', '10'])
        ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1]); ax.set_yticklabels(['$10^{-4}$', '$10^{-3}$', '$10^{-2}$', '$10^{-1}$', '1'])
        ax.set_xlabel('|daily return| (%)'); ax.text(0.04, 2.2e-4, t, color=FOC[t], fontsize=9)
        ax.text(u * 100 * 1.08, 0.75, f'u = {k.u_pct:.2f}%', color='#6B6B6B', fontsize=7)
        ax.text(0.04, 6e-4, f'rim index {al:.2f}', color='#9c4115', fontsize=7)
        panel_letter(ax, let, dx=-0.2 if let == 'a' else -0.06)
    axs[0].set_ylabel('Share of days with larger |r|')
    fig.legend(handles=hh, loc='outside lower center', ncols=4, fontsize=7)
    fig.savefig(out / 'fig_kylix.png')
    plt.close(fig)

    # ---- Table 10
    f2 = latex_num
    L = [r"\begin{table}[H]", r"\caption{The kylix of returns and the tail index from three slices. Threshold $u$ between the exponential bulk and the Pareto rim of $|r|$ (as a percentile and in per cent), chosen to minimize the Kolmogorov--Smirnov (KS) distance; maximum-likelihood index of the rim above $u$; KS distance of the composite and of a pure exponential; L-skewness $\tau_3$ and L-kurtosis $\tau_4$ of $|r|$ (exponential: $1/3$ and $1/6$); three-slice estimates of the rim's index from the quartiles of $|r|$ above $u$: the band's exact mean, the trapezoid, Simpson's rule and Bowley's skewness.\label{tab:kylix}}",
         r"\begin{adjustwidth}{-\extralength}{0cm}", r"\begin{tabularx}{\fulllength}{lCCCCCCCCCCC}", r"\toprule",
         r"\textbf{Fund} & \textbf{$u$ (pctl)} & \textbf{$u$ (\%)} & \textbf{Rim index} & \textbf{KS} & \textbf{KS exp.} & \textbf{$\tau_3$} & \textbf{$\tau_4$} & \textbf{Band} & \textbf{Trap.} & \textbf{Simpson} & \textbf{Bowley}\\", r"\midrule"]
    for _, k in ky.iterrows():
        L.append(f"{k.ticker} & {k.q_u * 100:.1f} & {f2(k.u_pct)} & {f2(k.alpha_tail)} & {f2(k.ks, 3)} & {f2(k.ks_pure_exp, 3)} & {f2(k.tau3, 3)} & {f2(k.tau4, 3)} & {f2(k.tail_band_exact)} & {f2(k.tail_trapezoid)} & {f2(k.tail_simpson)} & {f2(k.tail_bowley)}\\\\")
    L += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}", r"\end{table}"]
    (out / 'table4_kylix.tex').write_text('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
