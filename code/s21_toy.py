"""The ten-day example used throughout the paper (Examples 1-10 and Figure 2, fig_toy).

Usage: python code/s21_toy.py [--out output]
No data are read; the --data argument is accepted and ignored. The example is the record of daily
price changes r = (+1, +2, -1, +1, +1, -3, -6, +4, +1, 0) of a stock that starts at 100, so that the
change is also roughly the return in per cent. Prints every number quoted in the examples and writes
toy_numbers.csv (one row per quantity) and fig_toy.png.

Random orders (Example 8 and 9) are all 10! orders of the ten days, enumerated exactly.
"""
import sys
import itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, set_style, panel_letter, gini, ORG, BLUE

R = np.array([1, 2, -1, 1, 1, -3, -6, 4, 1, 0], dtype=float)


def main():
    _, out = parse_args(__doc__)
    r = R; n = len(r); mu = r.mean(); M = np.median(r)
    q = {}
    def put(k, v): q[k] = float(v)
    # Example 1: the variance vessel
    sq = (r - mu) ** 2
    put('mean', mu); put('median', M); put('sum_sq', sq.sum()); put('variance', sq.mean()); put('sd', np.sqrt(sq.mean()))
    s = np.sort(sq)
    put('top1_share', s[-1] / s.sum()); put('top2_share', s[-2:].sum() / s.sum())
    put('gini_sq', gini(sq)); put('centroid_height_solid', (1 + gini(sq)) / 2)
    hgt = (np.arange(1, n + 1) - 0.5) / n
    put('centroid_height_solid_direct', np.sum(s * hgt) / s.sum())
    # Example 2: wall, Pappus, two-level record, gyration
    a = np.abs(r - mu); sd = np.sqrt(sq.mean()); mad = a.mean()
    put('MAD', mad); put('MAD_over_sd', mad / sd); put('xbar', sd ** 2 / (2 * mad)); put('Rstar', sd ** 2 / mad)
    put('h', (mad / sd) ** 2); put('days_above_MAD', np.sum(a > mad)); put('days_above_Rstar', np.sum(a > sd ** 2 / mad))
    put('gini_abs', gini(a)); put('centroid_height_halfsilhouette', (1 + gini(a)) / 2)
    put('kurtosis', np.mean(a ** 4) / sd ** 4); put('k', np.sqrt(np.mean(a ** 4) / (2 * sd ** 2)))
    # Example 3: straddles under the toy pricing measure (price tomorrow 100 + r, each with probability 1/10)
    S = 100 + r; F = S.mean()
    put('forward', F); put('call_fwd', np.mean(np.maximum(S - F, 0))); put('put_fwd', np.mean(np.maximum(F - S, 0)))
    put('straddle_fwd', np.mean(np.abs(S - F))); put('pietra_pct', 100 * np.mean(np.maximum(S - F, 0)) / F)
    K = 100 + M
    put('strike_median', K); put('call_med', np.mean(np.maximum(S - K, 0))); put('put_med', np.mean(np.maximum(K - S, 0)))
    put('H', np.mean(np.abs(r - M)))
    srt = np.sort(r); lo, hi = srt[:n // 2], srt[n // 2:]
    put('mu_L', lo.mean()); put('mu_R', hi.mean()); put('u', hi.mean() - M); put('d', M - lo.mean())
    put('G', (mu - M) / np.mean(np.abs(r - M)))
    # Example 4: MAD kurtosis and the waist
    HL = np.mean(np.abs(lo - np.median(lo))); HR = np.mean(np.abs(hi - np.median(hi)))
    put('Q1', np.median(lo)); put('Q3', np.median(hi)); put('H_L', HL); put('H_R', HR)
    put('K', (HL + HR) / (2 * np.mean(np.abs(r - M))))
    put('MedAD', np.median(np.abs(r - M)))
    # Example 5: L-scale, for the ten days as the law
    lam2 = 0.5 * np.mean(np.abs(r[:, None] - r[None, :]))
    put('lambda2', lam2); put('avg_straddle_over_strikes', 2 * lam2); put('sd_over_sqrt3', sd / np.sqrt(3))
    # Example 6: the axes, alpha = 0.2
    A = 0.2
    put('volume_about_median_per_pi', np.mean((r - M) ** 2))
    cs = np.linspace(-6, 4, 100001)
    wg = np.array([np.mean(np.where(r < c, (1 - A) * (c - r), A * (r - c))) for c in cs])
    put('least_weighted_wall', wg.min()); put('argmin_lo', cs[np.isclose(wg, wg.min(), atol=1e-9)].min())
    put('argmin_hi', cs[np.isclose(wg, wg.min(), atol=1e-9)].max())
    put('ES20', srt[:int(A * n)].mean()); put('ES20_dev', mu - srt[:int(A * n)].mean())
    put('expectile20', optimize.brentq(lambda t: A * np.mean(np.maximum(r - t, 0)) - (1 - A) * np.mean(np.maximum(t - r, 0)), -6, 4))
    # Example 8 and 9: time order, over all 10! orders
    perms = np.array(list(itertools.permutations(range(n))), dtype=np.int8)
    X = r[perms]
    W = X[:, :-1] ** 2 + X[:, 1:] ** 2                      # two-day windows of squared returns
    C = W.max(1) / sq.sum(); top = np.sort(sq)[-2:].sum() / sq.sum()
    Wa = (r[:-1] ** 2 + r[1:] ** 2)
    put('C2_actual', Wa.max() / sq.sum()); put('top2_bound', top); put('kappa_actual', Wa.max() / sq.sum() / top)
    put('kappa_mean_random', (C / top).mean()); put('share_kappa1_random', np.mean(np.isclose(C / top, 1)))
    P = np.concatenate([np.zeros((len(X), 1)), np.cumsum(X, 1)], 1)
    MDDs = (np.maximum.accumulate(P, 1) - P).max(1)
    p = 100 + np.concatenate([[0], np.cumsum(r)]); D = np.maximum.accumulate(p) - p
    put('MDD', D.max()); put('MDD_pct', 100 * D.max() / np.maximum.accumulate(p)[np.argmax(D)])
    put('largest_loss', -r.min()); put('sum_losses', np.sum(np.maximum(-r, 0)))
    put('days_at_high', np.sum(D[1:] == 0)); put('mean_depth', D[1:].mean()); put('rms_depth', np.sqrt(np.mean(D[1:] ** 2)))
    put('MDD_random_median', np.median(MDDs)); put('MDD_random_mean', MDDs.mean())
    put('share_random_below', np.mean(MDDs < D.max())); put('share_random_equal', np.mean(MDDs == D.max()))
    put('MDD_random_min', MDDs.min()); put('MDD_random_max', MDDs.max())
    t = pd.Series(q); t.to_csv(out / 'toy_numbers.csv', header=['value'])
    for k, v in q.items(): print(f'{k:32s} {v: .4f}')
    print('drawdowns by day', D[1:]); print('prices', p)

    # ---------------------------------------------------------------- Figure 2
    plt = set_style()
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.8), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    ax = axs[0]
    rad = np.sort(a)
    for i, x in enumerate(rad):
        ax.add_patch(plt.Rectangle((-x, i / n), 2 * x, 1 / n, facecolor='#cddbeb', edgecolor='#1f4e8c', lw=0.7))
        v = r[np.argsort(a, kind="stable")][i]
        ax.text(7.0, (i + 0.5) / n, '0' if v == 0 else f'{v:+.0f}', fontsize=7, va='center', ha='center')
    ax.plot([-sd, -sd, sd, sd], [0, 1, 1, 0], color='#6B6B6B', ls='--', lw=0.9)
    yc = (1 + gini(sq)) / 2
    ax.plot(0, yc, 'D', ms=5, mfc='#1a1a1a', mec='white', zorder=5)
    ax.annotate(f'centroid of\nthe water,\nheight {yc:.2f}', xy=(0, yc), xytext=(-6.9, 0.25), fontsize=7,
                arrowprops=dict(arrowstyle='-', lw=0.6))
    ax.set_xlim(-7, 7.6); ax.set_ylim(0, 1.02); ax.set_xlabel('radius |r| (one disc per day)')
    ax.set_ylabel('rank of the day'); ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xticklabels(['6', '3', '0', '3', '6'])
    panel_letter(ax, 'a', dx=-0.22)

    ax = axs[1]
    for i, x in enumerate(rad):
        ax.add_patch(plt.Rectangle((0, i / n), x, 1 / n, facecolor='#cddbeb', edgecolor='#1f4e8c', lw=0.7))
    Rs = sd ** 2 / mad; h = (mad / sd) ** 2
    ax.plot([0, Rs, Rs, 0], [1 - h, 1 - h, 1, 1], color='#6B6B6B', ls='--', lw=0.9)
    ax.plot(mad, 0.5, 'o', ms=6, mfc=ORG, mec='white', zorder=5)
    ax.plot(sd ** 2 / (2 * mad), (1 + gini(a)) / 2, 's', ms=6, mfc='#1f4e8c', mec='white', zorder=5)
    ax.annotate(f'wall centroid: MAD = {mad:.0f}', xy=(mad, 0.5), xytext=(2.3, 0.1), fontsize=7, color=ORG,
                arrowprops=dict(arrowstyle='-', color=ORG, lw=0.6))
    ax.annotate(f'silhouette centroid:\n$\\bar x$ = {sd ** 2 / (2 * mad):.2f}', xy=(sd ** 2 / (2 * mad), (1 + gini(a)) / 2),
                xytext=(3.0, 0.62), fontsize=7, color='#1f4e8c', arrowprops=dict(arrowstyle='-', color='#1f4e8c', lw=0.6))
    ax.text(Rs + 0.15, 1 - h - 0.07, f'two-level record:\n4/7 of days move {Rs:.1f}', fontsize=7, color='#4d4d4d', va='top')
    ax.set_xlim(0, 6.6); ax.set_ylim(0, 1.02); ax.set_xlabel('distance from the axis'); ax.set_yticks([])
    panel_letter(ax, 'b', dx=-0.05)

    ax = axs[2]
    days = np.arange(0, n + 1)
    top_ = np.maximum.accumulate(p)
    ax.fill_between(days, p, top_, color='#9ec1e6', lw=0, step=None)
    ax.plot(days, p, 'o-', color='#1a1a1a', ms=3, lw=1)
    ax.plot(days, top_, color='#1f4e8c', ls='--', lw=0.9)
    k = int(np.argmax(D))
    ax.annotate('', xy=(k, p[k]), xytext=(k, top_[k]), arrowprops=dict(arrowstyle='<->', color=ORG, lw=1))
    ax.text(7.35, 93.4, f'deepest pool:\n{D[k]:.0f} (from 104 to 95)\n6 ≤ 9 ≤ 10', color=ORG, fontsize=7)
    ax.set_xlabel('day'); ax.set_ylabel('price'); ax.set_xticks(range(0, 11, 2)); ax.set_ylim(93, 106)
    panel_letter(ax, 'c', dx=-0.2)
    # Shows: The ten-day example: (a) its variance vessel, ten discs of radius |r|, centroid of water at height 0.84; (b) half-silhouette, MAD 2, x-bar 1.75, two-level record; (c) price path with its one pool, depth 9.
    # Methods:
    # 1. The record r = (+1, +2, -1, +1, +1, -3, -6, +4, +1, 0), mean 0; prices start at 100.
    # 2. (a) One disc per day, radius |r|, thickness 1/10, re-stacked from calmest to wildest; dashed: the cylinder of equal volume.
    # 3. (b) The right half of (a), with the centroids of the profile and of the half-silhouette, and the two-level record with the same volume and wall.
    # 4. (c) Price, running high (dashed) and the water between them.
    fig.savefig(out / 'fig_toy.png')
    return fig


if __name__ == '__main__':
    main()
