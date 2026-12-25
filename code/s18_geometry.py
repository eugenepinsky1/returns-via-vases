"""Section 5.2, "Centroids, Gyration and Axes": Pappus's theorems, the typical slices, the
equivalent two-level record, the radius of gyration and the four axes (Figure 11, Tables 5 and 6).

Usage: python code/s18_geometry.py [--data data/etf_data] [--out output]
Reads daily log returns (log_returns.csv). With rho_t = |r_t - mean| and the vessel of discs of
radius rho_t and thickness 1/n, writes geometry.csv with, for each fund:
  sd and MAD (per cent); h = (MAD/sd)^2 and R* = sd^2/MAD, the two-level record (a share h of days
  moving R*, the rest not at all) with the same volume and the same wall; the percentile ranks of
  the days whose deviation equals MAD, sd and R*; the heights of the centroids of the half-silhouette
  and of the solid, (1 + Gini of |r - mean|)/2 and (1 + Gini of (r - mean)^2)/2; the solid's radius of
  gyration about its axis, k = sqrt(E rho^4 / (2 E rho^2)), and kurtosis = 2 (k/sd)^2; mean, median,
  the 5% value-at-risk (quantile), the 5% expected shortfall (mean of the days at or below it), its
  deviation mean - ES, and the 5% expectile.
Also writes table_geometry.tex (rows of Table 5) and fig_geometry.png (Figure 11).
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns, set_style, panel_letter, gini, latex_num, BLUE, ORG

FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]
A = 0.05                                    # level of the weighted wall and weighted water


def expectile(r, a):
    """The a-expectile: the axis of least weighted water, weights 1 - a below and a above."""
    return optimize.brentq(lambda t: a * np.mean(np.maximum(r - t, 0)) - (1 - a) * np.mean(np.maximum(t - r, 0)),
                           r.min(), r.max())


def main():
    data, out = parse_args(__doc__)
    R = load_returns(data)[FUNDS].dropna()
    rows = []
    for f in FUNDS:
        r = R[f].values; mu = r.mean(); rho = np.abs(r - mu)
        sd = np.sqrt(np.mean(rho ** 2)); mad = rho.mean(); Rs = sd ** 2 / mad
        k = np.sqrt(np.mean(rho ** 4) / (2 * sd ** 2))
        var = np.quantile(r, A); es = r[r <= var].mean()
        rows.append(dict(ticker=f, sd_pct=100 * sd, mad_pct=100 * mad, h=(mad / sd) ** 2, Rstar_over_sd=Rs / sd,
                         rank_mad=(rho < mad).mean(), rank_sd=(rho < sd).mean(), rank_Rstar=(rho < Rs).mean(),
                         height_silhouette=(1 + gini(rho)) / 2, height_solid=(1 + gini(rho ** 2)) / 2,
                         k_over_sd=k / sd, kurtosis=2 * (k / sd) ** 2,
                         mean_pct=100 * mu, median_pct=100 * np.median(r), var5_pct=100 * var, es5_pct=100 * es,
                         es5_dev_pct=100 * (mu - es), expectile5_pct=100 * expectile(r, A)))
    t = pd.DataFrame(rows); t.round(5).to_csv(out / 'geometry.csv', index=False)
    print(t.round(3).to_string(index=False))
    with open(out / 'table_geometry.tex', 'w') as fh:
        for _, x in t.iterrows():
            fh.write(f"{x.ticker} & {latex_num(x.h, 2)} & {latex_num(x.Rstar_over_sd, 2)} & {latex_num(x.rank_Rstar, 2)} & "
                     f"{latex_num(x.height_silhouette, 3)} & {latex_num(x.height_solid, 3)} & {latex_num(x.k_over_sd, 2)} & "
                     f"{latex_num(x.var5_pct, 2)} & {latex_num(x.es5_pct, 2)} & {latex_num(x.expectile5_pct, 2)}\\\\\n")
    print(open(out / 'table_geometry.tex').read())

    # ---------------------------------------------------------------- Figure 11
    plt = set_style()
    r = R['SPY'].values; mu = r.mean(); rho = np.sort(np.abs(r - mu)); n = len(r)
    sd = np.sqrt(np.mean(rho ** 2)); x = rho / sd; mad = x.mean(); Rs = 1 / mad; h = mad ** 2
    hgt = (np.arange(1, n + 1) - 0.5) / n
    xbar = 1 / (2 * mad); ysil = (1 + gini(x)) / 2; ysol = (1 + gini(x ** 2)) / 2
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.15]))

    ax = axs[0]
    keep = hgt <= 0.995
    ax.fill_betweenx(hgt[keep], 0, x[keep], color='#dce6f2', lw=0)
    ax.plot(x[keep], hgt[keep], color='#1f4e8c', lw=1.1)
    ax.plot([0, Rs, Rs, 0], [1 - h, 1 - h, 1, 1], color='#6B6B6B', lw=1, ls='--')
    ax.annotate(f'two-level record:\n{100 * h:.0f}% of days move {Rs:.2f}σ,\nthe rest not at all', xy=(Rs, 1 - h + 0.12),
                xytext=(1.85, 0.42), fontsize=7, color='#4d4d4d', arrowprops=dict(arrowstyle='-', color='#6B6B6B', lw=0.6))
    pts = ((mad, 0.5, 'o', ORG, 'wall (profile curve)'), (xbar, ysil, 's', '#1f4e8c', 'half-silhouette'),
           (0, ysol, 'D', '#1a1a1a', 'water (solid)'))
    for px, py, m, c, lab in pts:
        ax.plot(px, py, m, ms=6, mfc=c, mec='white', mew=0.8, zorder=6, clip_on=False)
    ax.annotate(f'centroid of the wall\n({mad:.2f}σ, height 0.50)', xy=(mad, 0.5), xytext=(1.85, 0.15), fontsize=7,
                color=ORG, arrowprops=dict(arrowstyle='-', color=ORG, lw=0.6))
    ax.annotate(f'centroid of the half-silhouette\n({xbar:.2f}σ, height {ysil:.2f})', xy=(xbar, ysil), xytext=(1.85, 0.68),
                fontsize=7, color='#1f4e8c', arrowprops=dict(arrowstyle='-', color='#1f4e8c', lw=0.6))
    ax.annotate(f'centroid of the water\n(on the axis, height {ysol:.2f})', xy=(0, ysol), xytext=(0.25, 1.06), fontsize=7,
                arrowprops=dict(arrowstyle='-', color='#1a1a1a', lw=0.6))
    ax.set_xlim(0, 4.3); ax.set_ylim(0, 1.0)
    ax.set_xlabel('distance from the axis, |r − mean| / σ'); ax.set_ylabel('rank of the day (calmest 0, wildest 1)')
    panel_letter(ax, 'a', dx=-0.16, dy=1.13)

    ax = axs[1]
    c = np.linspace(-0.035, 0.02, 1101); rr = R['SPY'].values
    def wgt(ci): return np.where(rr < ci, 1 - A, A)
    curves = (
        ('water (variance)', [np.mean((rr - ci) ** 2) for ci in c], '#1f4e8c', '-'),
        ('wall (absolute deviation)', [np.mean(np.abs(rr - ci)) for ci in c], ORG, '-'),
        (f'weighted water, {1 - A:.2f} below : {A:.2f} above', [np.mean(wgt(ci) * (rr - ci) ** 2) for ci in c], '#1f4e8c', '--'),
        (f'weighted wall, {1 - A:.2f} below : {A:.2f} above', [np.mean(wgt(ci) * np.abs(rr - ci)) for ci in c], ORG, '--'))
    for lab, y, col, ls in curves:
        y = np.asarray(y); ax.plot(100 * c, y / y.min(), color=col, ls=ls, lw=1.3, label=lab)
        i = np.argmin(y); ax.plot(100 * c[i], 1, 'o', ms=4, color=col, zorder=5)
    ax.text(100 * np.median(rr) + 0.1, 0.93, 'mean, median', fontsize=7, ha='left', va='top')
    ax.text(100 * expectile(rr, A) + 0.08, 0.93, '5% expectile', fontsize=7, ha='left', va='top')
    ax.text(100 * np.quantile(rr, A) - 0.08, 0.93, '5% VaR', fontsize=7, ha='right', va='top')
    ax.set_xlim(-3.5, 2); ax.set_ylim(0.65, 2.6)
    ax.set_xlabel('position of the axis, daily return (%)'); ax.set_ylabel('cost relative to its minimum')
    ax.legend(loc='upper center', fontsize=7, handlelength=2.2, ncols=2, bbox_to_anchor=(0.45, -0.2))
    panel_letter(ax, 'b', dx=-0.14, dy=1.13)
    # Shows: Centroids and axes of SPY's vessel: (a) half-profile |r-mean|/sigma against day rank with three centroids and the two-level record (44% of days move 1.50 sigma); (b) cost of four axes, minima at mean/median, 5% expectile, 5% VaR.
    # Methods:
    # 1. SPY daily log returns, 7043 days, 23 Dec 1998 to 23 Dec 2026; deviations from the mean, sorted, in units of sigma.
    # 2. (a) Centroids: of the profile curve (MAD, height 1/2), of the half-silhouette (sigma^2/(2 MAD), height (1+Gini of |r|)/2), of the solid (height (1+Gini of r^2)/2).
    # 3. (a) Two-level record: share (MAD/sigma)^2 of days moving sigma^2/MAD, with the same volume and wall; profile drawn to the 99.5th percentile.
    # 4. (b) Mean over days of (r-c)^2, |r-c|, and the same with weight 0.95 below c and 0.05 above, each divided by its minimum over c.
    fig.savefig(out / 'fig_geometry.png')
    return fig


if __name__ == '__main__':
    main()
