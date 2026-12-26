"""The ten-day example used throughout the paper (Examples 1-13 and their figures, fig_toy01 to fig_toy12).

Usage: python code/s21_toy.py [--out output]
No data are read; the --data argument is accepted and ignored. The example is the record of daily
price changes r = (+1, +2, -1, +1, +1, -3, -6, +4, +1, 0) of a stock that starts at 100, so that the
change is also roughly the return in per cent. Prints every number quoted in the examples and writes
toy_numbers.csv (one row per quantity) and fig_toy01_vessel.png to fig_toy10_pools.png.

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
RN = np.array([1, 0, 0, 1, 1, 0, -4, 1, 1, 1], dtype=float)   # night moves (close to open); day = R - RN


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
    # Example 11: night and day
    rn_ = RN; rd_ = r - RN
    put('night_var', np.mean((rn_ - rn_.mean()) ** 2)); put('day_var', np.mean((rd_ - rd_.mean()) ** 2))
    put('cross', 2 * np.mean((rn_ - rn_.mean()) * (rd_ - rd_.mean())))
    put('night_top_share', np.max(rn_ ** 2) / np.sum(rn_ ** 2)); put('day_top_share', np.max(rd_ ** 2) / np.sum(rd_ ** 2))
    put('night_mean', rn_.mean()); put('day_mean', rd_.mean())
    put('night_share', np.var(rn_) / np.var(r)); put('day_share', np.var(rd_) / np.var(r)); put('cross_share', 2 * np.mean((rn_ - rn_.mean()) * (rd_ - rd_.mean())) / np.var(r))
    put('night_top_share_demeaned', np.max((rn_ - rn_.mean()) ** 2) / np.sum((rn_ - rn_.mean()) ** 2)); put('day_top_share_demeaned', np.max((rd_ - rd_.mean()) ** 2) / np.sum((rd_ - rd_.mean()) ** 2))
    put('night_H', np.mean(np.abs(rn_ - np.median(rn_)))); put('day_H', np.mean(np.abs(rd_ - np.median(rd_)))); put('full_H', np.mean(np.abs(r - np.median(r))))
    put('opens_check', np.sum(np.abs((100 + np.concatenate([[0], np.cumsum(r)]))[:-1] + rn_ - (100 + np.cumsum(r) - rd_))))
    # Example 1, signed: realized semivariances, split at zero (up days r >= 0)
    upd = r >= 0
    put('up_days', upd.sum()); put('down_days', (~upd).sum())
    put('rs_up', np.sum(r[upd] ** 2) / n); put('rs_down', np.sum(r[~upd] ** 2) / n)
    put('rs_down_share', np.sum(r[~upd] ** 2) / np.sum(r ** 2))
    put('mean_up_move', r[upd].mean()); put('mean_down_move', r[~upd].mean())
    put('gini_sq_up', gini(r[upd] ** 2)); put('gini_sq_down', gini(r[~upd] ** 2))
    # Small tables in the examples: wall split, shape three ways, risk denominators of reward-to-risk ratios
    put('wall_up', np.sum(np.abs(r[upd])) / n); put('wall_down', np.sum(np.abs(r[~upd])) / n)
    put('xbar_up', np.sum(r[upd] ** 2) / (2 * np.sum(np.abs(r[upd])))); put('xbar_down', np.sum(r[~upd] ** 2) / (2 * np.sum(np.abs(r[~upd]))))
    m2 = np.mean((r - mu) ** 2); put('skew_moment', np.mean((r - mu) ** 3) / m2 ** 1.5); put('exkurt_moment', np.mean((r - mu) ** 4) / m2 ** 2 - 3)
    xs_ = np.sort(r); ii = np.arange(1, n + 1)
    bb = [np.mean(xs_ * np.prod([(ii - 1 - k) / (n - 1 - k) for k in range(j)], axis=0)) for j in range(4)]
    l2_, l3_, l4_ = 2 * bb[1] - bb[0], 6 * bb[2] - 6 * bb[1] + bb[0], 20 * bb[3] - 30 * bb[2] + 12 * bb[1] - bb[0]
    put('lmom_l2_unbiased', l2_); put('tau3', l3_ / l2_); put('tau4', l4_ / l2_)
    put('downside_dev0', np.sqrt(np.sum(r[~upd] ** 2) / n)); put('ulcer', np.sqrt(np.mean(D[1:] ** 2))); put('mean_dd', np.mean(D[1:]))
    put('mdd', D.max()); put('omega0', np.sum(r[upd]) / -np.sum(r[~upd]))
    # Section 5.3 example: Pietra index and Gini coefficient of gross returns X_t = p_t / p_{t-1}
    Xg = p[1:] / p[:-1]; Xb = Xg.mean(); madX = np.mean(np.abs(Xg - Xb))
    put('gross_mean', Xb); put('gross_mad', madX); put('gross_pietra', madX / (2 * Xb)); put('gross_gini', gini(Xg))
    put('gross_days_above_mean', np.sum(Xg > Xb)); put('gross_poured', np.sum(np.clip(Xg - Xb, 0, None)) / np.sum(Xg))
    put('simple_mad_half', np.mean(np.abs((Xg - 1) - (Xg - 1).mean())) / 2); put('log_mad_half', np.mean(np.abs(np.log(Xg) - np.log(Xg).mean())) / 2)
    put('gross_min', Xg.min()); put('gross_max', Xg.max())
    # Item: Gini of r^2 within each colour (Table 3's columns)
    put('gini_sq_all', gini(r ** 2))
    # Item: octile approximations of H, G and K (Table 8), with numpy's default quantiles as in s22
    from s22_octiles import rules
    Oc = np.quantile(r, [i / 8 for i in range(1, 8)]); qo = rules(Oc)
    for i_, v_ in enumerate(Oc, 1): put(f'octile_{i_}', v_)
    for k_ in ['h_mid', 'h_rect', 'h_ct', 'g_mid', 'g_ct', 'k_mid', 'k_ct', 'cl', 'cr']: put('oct_' + k_, qo[k_])
    # Item: L-moments of |r| against the exponential (Table 10), Hill on the top 3, three slices of |r| > 0
    from common import lmom_ratios, hill
    _, t3a, t4a = lmom_ratios(np.abs(r)); put('abs_tau3', t3a); put('abs_tau4', t4a)
    put('hill_k3', hill(np.abs(r), 3)); put('hill_k4', hill(np.abs(r), 4))
    ab = np.abs(r[r != 0]); Q1a, Ma, Q3a = np.quantile(ab, [.25, .5, .75]); put('abs_Q1', Q1a); put('abs_M', Ma); put('abs_Q3', Q3a)
    put('three_trapezoid', (Q1a + Q3a) / (2 * (Q3a - Q1a)))
    # Item: two-day vessels (Table 15), non-overlapping two-day sums averaged over the two starting days
    def hstats(x):
        d = x - x.mean(); return gini(d * d), np.mean(np.abs(d)) / np.sqrt(np.mean(d * d))
    c_ = np.r_[0, np.cumsum(r)]; hs = np.mean([hstats(np.diff(c_[o::2])) for o in range(2)], 0)
    put('two_day_gini', hs[0]); put('two_day_geary', hs[1]); put('one_day_geary', np.mean(np.abs(r - mu)) / sd)
    for o in range(2): put(f'two_day_sums_start{o}_n', len(np.diff(c_[o::2])))
    t = pd.Series(q); t.to_csv(out / 'toy_numbers.csv', header=['value'])
    for k, v in q.items(): print(f'{k:32s} {v: .4f}')
    print('drawdowns by day', D[1:]); print('prices', p)

    # ---------------------------------------------------------------- ten small figures, one per example
    plt = set_style()
    GRN, GRN_L, GRN_M, PUR = '#1b7837', '#d9f0d3', '#a6dba0', '#762a83'   # example colours: greens, purple accent
    figs = {}
    SZ = (7.2, 3.0)
    rad = np.sort(a); order = np.argsort(a, kind='stable')

    RED, RED_L = '#b2182b', '#f4a582'   # down days (r < 0): red and hatched; up days (r >= 0): green
    def discs(ax, radii, full=True, fc=GRN_L, up=None):
        for i, x in enumerate(radii):
            pos = True if up is None else bool(up[i])
            ax.add_patch(plt.Rectangle((-x if full else 0, i / n), (2 if full else 1) * x, 1 / n, facecolor=fc if pos else RED_L,
                                       edgecolor=GRN if pos else RED, lw=0.7, hatch=None if pos else '////'))

    # 1. the record in time and its vessel, coloured by sign: (a) prices, (b) daily moves, (c) vessel, (d) up and down vessels
    upd = r >= 0
    def sdisc(ax, x0, y, rr, pos):
        ax.add_patch(plt.Rectangle((x0 - rr, y), 2 * rr, 1 / n, facecolor=GRN_L if pos else RED_L,
                                   edgecolor=GRN if pos else RED, lw=0.7, hatch=None if pos else '////'))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axs[0, 0]; days = np.arange(n + 1)
    for t_ in range(1, n + 1):
        ax.plot([t_ - 1, t_], [p[t_ - 1], p[t_]], color=GRN if upd[t_ - 1] else RED, lw=1.6)
    ax.plot(days, p, 'o', color='#1a1a1a', ms=3, zorder=3)
    ax.axhline(100, color='#bdbdbd', lw=0.6, zorder=0)
    ax.set_xticks(days); ax.set_xlabel('day'); ax.set_ylabel('price (value of 100 invested)')
    ax.set_title('prices', fontsize=8); ax.set_ylim(93.5, 106)
    ax = axs[0, 1]; d1 = np.arange(1, n + 1)
    for t_, v in zip(d1, r):
        ax.bar(t_, v, width=0.7, color=GRN_L if v >= 0 else RED_L, edgecolor=GRN if v >= 0 else RED, lw=0.7, hatch=None if v >= 0 else '////')
        ax.text(t_, v + (0.35 if v >= 0 else -0.35), '0' if v == 0 else f'{v:+.0f}', ha='center', va='bottom' if v >= 0 else 'top', fontsize=7,
                color=GRN if v >= 0 else RED)
    ax.axhline(0, color='#1a1a1a', lw=0.6); ax.set_xticks(d1); ax.set_xlabel('day'); ax.set_ylabel('move r (≈ return in %)')
    ax.set_ylim(-7.8, 5.8); ax.set_title('daily moves: 7 up (green), 3 down (red)', fontsize=8)
    ax = axs[1, 0]
    for i, k in enumerate(order):
        sdisc(ax, 0, i / n, a[k], upd[k])
        v = r[k]; ax.text(7.0, (i + 0.5) / n, '0' if v == 0 else f'{v:+.0f}', fontsize=7, va='center', ha='center', color=GRN if v >= 0 else RED)
    ax.plot([-sd, -sd, sd, sd], [0, 1, 1, 0], color='#6B6B6B', ls='--', lw=0.9)
    yc = (1 + gini(sq)) / 2
    ax.plot(0, yc, 'D', ms=5, mfc='#1a1a1a', mec='white', zorder=5)
    ax.annotate(f'center of\nmass, {yc:.2f}', xy=(0, yc), xytext=(-12.3, 0.55), fontsize=7, arrowprops=dict(arrowstyle='-', lw=0.6))
    ax.annotate('crash day:\n36 of 70, 51%', xy=(-6, 0.95), xytext=(-12.3, 0.24), fontsize=7, arrowprops=dict(arrowstyle='-', lw=0.6))
    ax.set_xlim(-12.6, 7.8); ax.set_ylim(0, 1.03); ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xticklabels(['6', '3', '0', '3', '6'])
    ax.set_xlabel('radius |r| (one disc per day)'); ax.set_ylabel('rank of the day'); ax.spines['left'].set_bounds(0, 1)
    ax.set_title('the vessel, re-stacked', fontsize=8)
    ax = axs[1, 1]; cx = {True: 0.0, False: 13.0}
    for pos in (True, False):
        idx = [k for k in order if upd[k] == pos]
        for i, k in enumerate(idx): sdisc(ax, cx[pos], i / n, a[k], pos)
        vv = np.sum(r[idx] ** 2) / n
        ax.text(cx[pos], len(idx) / n + 0.04, f"{'up' if pos else 'down'} days: {len(idx)} of 10\nvolume {vv:.1f} ({vv / sd ** 2:.0%})",
                ha='center', va='bottom', fontsize=7, color=GRN if pos else RED)
    ax.text(6.5, 0.02, f'volume 7 = {np.sum(r[upd] ** 2) / n:.1f} + {np.sum(r[~upd] ** 2) / n:.1f}', ha='center', fontsize=7)
    ax.set_xlim(-7, 20); ax.set_ylim(0, 1.03); ax.set_xticks([]); ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_bounds(0, 1); ax.set_title('split at zero into an up and a down vessel', fontsize=8)
    for axx, L in zip(axs.flat, 'abcd'):
        panel_letter(axx, L)
    figs['fig_toy01_vessel'] = fig

    # 2. volume and wall: silhouette against the cylinder of equal volume
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    discs(ax, rad, up=r[order] >= 0)
    off = 9.5
    ax.add_patch(plt.Rectangle((off - sd, 0), 2 * sd, 1, facecolor='#eeeeee', edgecolor='#6B6B6B', lw=0.9))
    ax.text(0, 1.04, f'the record\nsilhouette 4, wall 4π', ha='center', va='bottom', fontsize=7)
    ax.text(off, 1.04, f'cylinder, radius √7\nsilhouette {2 * sd:.2f}, wall {2 * sd:.2f}π', ha='center', va='bottom', fontsize=7)
    ax.text(0, -0.12, 'volume 7π', ha='center', va='top', fontsize=7)
    ax.text(off, -0.12, 'volume 7π', ha='center', va='top', fontsize=7)
    ax.set_xlim(-6.5, off + 4); ax.set_ylim(-0.25, 1.3); ax.axis('off')
    figs['fig_toy02_wall'] = fig

    # 3. Pappus: half-silhouette with centroids and the two-level record
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    discs(ax, rad, full=False, up=r[order] >= 0)
    Rs = sd ** 2 / mad; hh = (mad / sd) ** 2; xb = sd ** 2 / (2 * mad); ys = (1 + gini(a)) / 2
    ax.plot([0, Rs, Rs, 0], [1 - hh, 1 - hh, 1, 1], color='#6B6B6B', ls='--', lw=0.9)
    ax.plot(mad, 0.5, 'o', ms=6, mfc=PUR, mec='white', zorder=5)
    ax.plot(xb, ys, 's', ms=6, mfc=GRN, mec='white', zorder=5)
    ax.annotate(f'centroid of the profile:\nMAD = 2, height 0.50', xy=(mad, 0.5), xytext=(2.8, 0.03), fontsize=7, color=PUR,
                arrowprops=dict(arrowstyle='-', color=PUR, lw=0.6))
    ax.annotate(f'centroid of the half-silhouette:\n$\\bar x$ = 1.75, height {ys:.2f}', xy=(xb, ys), xytext=(4.3, 0.6), fontsize=7,
                color=GRN, arrowprops=dict(arrowstyle='-', color=GRN, lw=0.6))
    ax.text(Rs + 0.1, 1 - hh - 0.03, 'two-level record:\n4/7 of days move 3.5', fontsize=7, color='#4d4d4d', va='top')
    ax.set_xlim(0, 7.5); ax.set_ylim(0, 1.02); ax.set_xlabel('distance from the axis'); ax.set_ylabel('rank of the day')
    figs['fig_toy03_pappus'] = fig

    # 4. four axes
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    cc = np.linspace(-5, 3, 801)
    wgt = lambda c: np.where(r < c, 1 - A, A)
    for lab, y, col, ls in (('water', [np.mean((r - c) ** 2) for c in cc], GRN, '-'),
                            ('wall', [np.mean(np.abs(r - c)) for c in cc], PUR, '-'),
                            ('weighted water', [np.mean(wgt(c) * (r - c) ** 2) for c in cc], GRN, '--'),
                            ('weighted wall', [np.mean(wgt(c) * np.abs(r - c)) for c in cc], PUR, '--')):
        y = np.asarray(y); ax.plot(cc, y / y.min(), color=col, ls=ls, lw=1.2, label=lab)
    ax.plot([0], [1], 'o', color=GRN, ms=4); ax.plot([1], [1], 'o', color=PUR, ms=4)
    ax.plot([q['expectile20']], [1], 'o', mfc='white', mec=GRN, ms=4); ax.plot([-3, -1], [1, 1], color=PUR, lw=3, alpha=0.6)
    ax.text(0, 0.8, 'mean 0', ha='center', fontsize=7); ax.text(1.6, 0.92, 'median 1', ha='left', fontsize=7, va='top')
    ax.text(q['expectile20'] + 0.2, 0.62, 'expectile\n−1.69', ha='center', fontsize=7); ax.text(-4.0, 0.62, 'VaR band\n−3 to −1', ha='center', fontsize=7)
    ax.set_ylim(0.55, 2.6); ax.set_xlim(-5, 3)
    ax.set_xlabel('position of the axis c'); ax.set_ylabel('cost / its minimum')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), fontsize=7, ncols=2, handlelength=1.8)
    figs['fig_toy04_axes'] = fig

    # 5. straddle at the forward
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    xs = np.linspace(92.5, 106, 200)
    ax.plot(xs, np.abs(xs - 100), color='#7f7f7f', lw=1)
    vals, cnt = np.unique(S, return_counts=True)
    for v, c in zip(vals, cnt):
        col = GRN if v > 100 else (RED if v < 100 else '#6B6B6B')
        ax.scatter([v] * c, [abs(v - 100)] * c, s=[18 * c], color=col, zorder=5)
        if c > 1: ax.text(v + 0.3, abs(v - 100) - 0.75, f'×{c}', fontsize=7, color=col)
    ax.axhline(2, color='#6B6B6B', ls='--', lw=0.8)
    ax.text(105.9, 0.4, 'dashed: average\npayoff 2 = MAD', ha='right', va='bottom', fontsize=7)
    ax.text(103.6, 5.0, 'call: 1', color=GRN, fontsize=7); ax.text(93.0, 5.0, 'put: 1', color=RED, fontsize=7)
    ax.set_xlabel('price tomorrow (strike 100 = forward)'); ax.set_ylabel('straddle payoff')
    ax.set_ylim(-0.3, 6.6)
    figs['fig_toy05_straddle'] = fig

    # 6. median axis: halves
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    srt_ = np.sort(r)
    ys_ = np.zeros(n)
    for v in np.unique(srt_):
        idx = np.where(srt_ == v)[0]; ys_[idx] = np.arange(len(idx)) * 0.18
    cols = [PUR] * 5 + [GRN] * 5
    ax.scatter(srt_, ys_, color=cols, s=26, zorder=5)
    ax.axvline(1, color='#1a1a1a', lw=0.9); ax.text(1, 1.32, 'median 1', ha='center', fontsize=7)
    for m_, col, lab in ((-1.8, PUR, 'down half: mean −1.8'), (1.8, GRN, 'up half: mean 1.8')):
        ax.plot([m_, m_], [-0.15, 0.85], color=col, ls='--', lw=0.9)
    ax.annotate('', xy=(-1.8, 0.95), xytext=(1, 0.95), arrowprops=dict(arrowstyle='<->', color=PUR, lw=0.9))
    ax.text(-0.4, 1.0, 'd = 2.8', color=PUR, fontsize=7, ha='center', va='bottom')
    ax.annotate('', xy=(1.8, 0.95), xytext=(1, 0.95), arrowprops=dict(arrowstyle='<->', color=GRN, lw=0.9))
    ax.text(1.4, 1.0, 'u = 0.8', color=GRN, fontsize=7, ha='left', va='bottom')
    ax.text(-6.4, 0.55, 'H = (u + d)/2 = 1.8\nG = (u − d)/(u + d) = −0.56', fontsize=7)
    ax.set_xlim(-6.8, 5); ax.set_ylim(-0.3, 1.5); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlabel('daily move')
    figs['fig_toy06_median'] = fig

    # 7. the waist and the two halves
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    om = np.argsort(np.abs(r - M), kind='stable'); dm = np.abs(r - M)[om]
    discs(ax, dm, up=r[om] >= 0)
    ax.plot([-1, 1], [0.5, 0.5], color=PUR, lw=2)
    ax.text(2.1, 0.5, 'waist: MedAD = 1', color=PUR, fontsize=7, va='center')
    ax.plot([-1.8, -1.8, 1.8, 1.8], [0, 1, 1, 0], color='#6B6B6B', ls='--', lw=0.9)
    ax.text(2.1, 0.04, 'dashed: H = 1.8\nK = (2 + 0.8)/(2·1.8) = 0.78', fontsize=7, color='#4d4d4d')
    ax.set_xlim(-7.8, 7.8); ax.set_ylim(0, 1.02); ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xticklabels(['6', '3', '0', '3', '6'])
    ax.set_xlabel('distance from the median |r − 1|'); ax.set_ylabel('rank of the day')
    figs['fig_toy07_waist'] = fig

    # 8. three straddles: price as a function of the strike
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    Ks = np.linspace(93, 105, 241)
    ax.plot(Ks, [np.mean(np.abs(S - k)) for k in Ks], color='#1a1a1a', lw=1.1)
    ax.plot(100, 2.0, 'o', color=GRN, ms=5); ax.annotate('forward: 2 (MAD)', xy=(100, 2.0), xytext=(96.3, 1.25), color=GRN, fontsize=7, arrowprops=dict(arrowstyle='-', color=GRN, lw=0.6))
    ax.plot(101, 1.8, 's', color=PUR, ms=5); ax.text(101.9, 1.55, 'median: 1.8 (H)', color=PUR, fontsize=7)
    ax.axhline(2 * q['lambda2'], color='#6B6B6B', ls='--', lw=0.8)
    ax.text(93.2, 2.85, 'dashed: 2λ₂ = 2.76', fontsize=7, va='bottom')
    ax.scatter(S, [np.mean(np.abs(S - k)) for k in S], s=10, color='#6B6B6B', zorder=4)
    ax.set_xlabel('strike'); ax.set_ylabel('straddle price'); ax.set_ylim(1.0, 6.8)
    figs['fig_toy08_lscale'] = fig

    # 9. clustering: squared moves in time order
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    days = np.arange(1, n + 1)
    for d_, v in zip(days, r):
        ax.bar(d_, v ** 2, color=(GRN_M if d_ == 8 else GRN_L) if v >= 0 else RED_L, edgecolor=GRN if v >= 0 else RED, lw=0.7,
               hatch=None if v >= 0 else '////')
    ax.axvspan(6.5, 8.5, color=PUR, alpha=0.12, lw=0)
    ax.text(7.5, 38, 'two-day window:\n52 of 70 = 74%,\nκ = 1', ha='center', va='bottom', fontsize=7, color=PUR)
    ax.set_xticks(days); ax.set_xlabel('day'); ax.set_ylabel('squared move (slice area)'); ax.set_ylim(0, 52)
    figs['fig_toy09_clustering'] = fig

    # 10. pools
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    dd = np.arange(0, n + 1); top_ = np.maximum.accumulate(p)
    ax.fill_between(dd, p, top_, color='#9ec1e6', lw=0)   # water of the pools in light blue as in the funds' pool figure; price segments green (up) and red (down)
    for t_ in range(1, n + 1):
        ax.plot([t_ - 1, t_], [p[t_ - 1], p[t_]], color=GRN if r[t_ - 1] >= 0 else RED, lw=1.4)
    ax.plot(dd, p, 'o', color='#1a1a1a', ms=3); ax.plot(dd, top_, color='#1f4e8c', ls='--', lw=0.9)
    k = int(np.argmax(D))
    ax.annotate('', xy=(k, p[k]), xytext=(k, top_[k]), arrowprops=dict(arrowstyle='<->', color=PUR, lw=1))
    ax.text(7.35, 93.4, 'deepest pool: 9\n6 ≤ 9 ≤ 10', color=PUR, fontsize=7)
    ax.set_xlabel('day'); ax.set_ylabel('price'); ax.set_xticks(range(0, 11, 2)); ax.set_ylim(93, 106)
    figs['fig_toy10_pools'] = fig
    # 11. night and day (night navy, day amber, close to close grey: green and red mean up and down days)
    NGT, DAYC, FULLC, FULL_L = '#1f4e8c', '#e08214', '#7f7f7f', '#e0e0e0'
    fig, ax = plt.subplots(figsize=SZ, layout='constrained')
    rd_ = r - RN; days = np.arange(1, n + 1)
    pos_n = np.where(RN > 0, RN, 0); neg_n = np.where(RN < 0, RN, 0)
    ax.bar(days - 0.2, RN, width=0.38, color=NGT, label='night move (close to open)')
    ax.bar(days + 0.2, rd_, width=0.38, color=DAYC, label='day move (open to close)')
    ax.plot(days, r, 'o', color=FULLC, ms=4, label='close-to-close move')
    ax.axhline(0, color='#1a1a1a', lw=0.6)
    ax.set_xticks(days); ax.set_xlabel('day'); ax.set_ylabel('move'); ax.set_ylim(-7, 5)
    ax.legend(loc='lower left', fontsize=7)
    figs['fig_toy11_night_day'] = fig
    # 12. night, day and close-to-close vessels side by side, night and day in the colours of the night-day bars, close to close in grey
    fig, axs = plt.subplots(1, 3, figsize=SZ, layout='constrained', sharey=True)
    parts = [('night (close to open)', RN, 'white', NGT, NGT), ('day (open to close)', r - RN, 'white', DAYC, DAYC),
             ('close to close', r, FULLC, FULL_L, '#bdbdbd')]
    vols = [np.var(x) for _, x, *_ in parts]; crossv = vols[2] - vols[0] - vols[1]
    for j, (ax, (title, x, ec, fc, fc7)) in enumerate(zip(axs, parts)):
        m = x.mean(); dev = np.abs(x - m); o = np.argsort(dev, kind='stable')
        for i, k in enumerate(o):
            crash = k == 6
            ax.add_patch(plt.Rectangle((m - dev[k], i / n), 2 * dev[k], 1 / n, facecolor=fc7 if crash else fc,
                                       edgecolor='#1a1a1a' if crash else ec, lw=1.4 if crash else 0.7, zorder=3 if crash else 2))
        sd_ = np.sqrt(vols[j]); ax.plot([m - sd_, m - sd_, m + sd_, m + sd_], [0, 1, 1, 0], color='#6B6B6B' if j == 2 else '#d9d9d9', ls='--', lw=0.9, zorder=5)
        ax.plot([m, m], [0, 1.0], color='#1a1a1a', lw=1.0, zorder=4)
        ax.set_title(title, fontsize=8, loc='center', color=(fc if j < 2 else '#1a1a1a'))
        ax.set_xlim(-6.6, 6.6); ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_ylim(0, 1.04)
        ax.spines['left'].set_bounds(0, 1)
        dr = f'{m:+.1f}'.replace('-', '−')
        ax.set_xlabel(f'volume {vols[j]:.2f}, drift {dr}' if j < 2 else
                      f'volume {vols[2]:.0f} = {vols[0]:.2f} + {vols[1]:.2f} + {crossv:.2f} (cross)\ndrift 0 = +0.2 − 0.2', fontsize=7, va='top')
    fig.supxlabel('half-width |r − drift| about each vessel\'s own drift (one disc per day)', fontsize=8)
    axs[0].set_ylabel('rank of the day')
    axs[0].annotate('day 7', xy=(-4.0, 0.95), xytext=(-6.4, 0.66), fontsize=7, color='#1a1a1a', arrowprops=dict(arrowstyle='-', lw=0.6, color='#1a1a1a'))
    figs['fig_toy12_night_day_vessels'] = fig
    # Shows: fig_toy01..12: one small picture per example of the ten-day record (vessel, wall, Pappus, axes, straddle, median halves, waist, straddle prices, clustering, pools, night and day moves, night and day vessels).
    # Methods:
    # 1. The record r = (+1, +2, -1, +1, +1, -3, -6, +4, +1, 0), mean 0, median 1; prices start at 100.
    # 1a. Figure 2 colours each day by sign (green r >= 0, red and hatched r < 0) and splits the vessel at zero into an up and a down vessel (realized semivariances).
    # 2. Vessels: one disc per day, radius |r| (or |r - 1| for the waist), re-stacked from calmest to wildest; green for r >= 0, red and hatched for r < 0.
    # 2a. Night and day: night move = open minus previous close, day move = close minus open; each vessel re-stacked about its own drift (mean), night and day in Figure 26's colours, close to close in light green; dashed cylinders of equal volume; day 7 outlined in black.
    # 3. Axes: mean of (r-c)^2, |r-c| and the same weighted 0.8 below c and 0.2 above, each over its minimum.
    # 4. Straddles: the ten days as equally likely moves of a price of 100; payoff |S-K|.
    for name, f in figs.items():
        f.savefig(out / f'{name}.png')
    return figs

if __name__ == '__main__':
    main()
