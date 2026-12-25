"""Sections 6 and 8: the schematic vessels of Figure 10 (fig_exponential_vessel: exponential bowl,
Pareto horn and the kylix) and Figure 14 (fig_hazard_ladder: the hazard ladder), with photographs
of real vessels from The Metropolitan Museum of Art's Open Access collection (public domain).

Usage: python code/s16_schematics.py [--data data/etf_data] [--out output]
Needs kylix_fit.csv (s05) in --out, for SPY's fitted bowl and rim, and the photographs in
figures/photos/ beside the code folder: met_cylinder_jar_548464.png (Met 12.187.5),
met_rhyton_326622.png (Met 1979.446) and met_kylix_253033.png (Met 29.131.6).
Writes fig_exponential_vessel.png and fig_hazard_ladder.png, and prints the Gini coefficient and
L-moment ratios of each law drawn.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize, special

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, set_style, panel_letter, ORG

PHOTOS = Path(__file__).resolve().parent.parent / 'figures' / 'photos'
LINE, FILL, FILL2 = '#1f4e8c', '#dce6f2', '#ecbb8a'
P = np.linspace(0, 1, 20001)[:-1] + 0.5 / 20000          # heights (probability levels)


def shape(Q):
    """Gini coefficient and L-moment ratios tau3, tau4 of the law with quantile values Q on P."""
    l1 = Q.mean()
    l2 = (Q * (2 * P - 1)).mean()
    l3 = (Q * (6 * P ** 2 - 6 * P + 1)).mean()
    l4 = (Q * (20 * P ** 3 - 30 * P ** 2 + 12 * P - 1)).mean()
    return l2 / l1, l3 / l2, l4 / l2          # Gini = lambda2 / lambda1


def pareto_shape(a):
    """Gini coefficient and L-moment ratios of a Pareto law with index a (a > 1)."""
    return 1 / (2 * a - 1), (a + 1) / (3 * a - 1), (a + 1) * (2 * a + 1) / ((3 * a - 1) * (4 * a - 1))


def vessel(ax, x0, Q, p, color=LINE, fill=FILL, wmax=None, scale=0.5, height=1.0, ls='-', lw=1.6, z=2):
    """Draw a vessel whose cross-sectional area at height p is Q(p): half-width proportional to sqrt(Q)."""
    w = scale * np.sqrt(np.maximum(Q, 0))
    if wmax is not None:
        w = np.minimum(w, wmax)
    y = p * height
    if fill:
        ax.fill_betweenx(y, x0 - w, x0 + w, color=fill, lw=0, zorder=z - 1)
    ax.plot(x0 - w, y, color=color, lw=lw, ls=ls, zorder=z); ax.plot(x0 + w, y, color=color, lw=lw, ls=ls, zorder=z)
    return w


def photo(fig, path, rect):
    """Place a photograph in figure coordinates rect = (left, bottom, width, height), keeping its aspect."""
    import matplotlib.image as mpimg
    img = mpimg.imread(path)
    ax = fig.add_axes(rect); ax.imshow(img); ax.set_axis_off(); ax.set_anchor('C')
    return ax


def main():
    data, out = parse_args(__doc__)
    plt = set_style()
    p = np.linspace(0, 0.995, 600)

    # ------------------------------------------------------------------ Figure 10
    cone = lambda q: 3 * q ** 2                                   # radius linear in height
    expo = lambda q: -np.log1p(-q)
    a15, xm15 = 1.5, 1 / 3
    par = lambda q: xm15 * (1 - q) ** (-1 / a15)
    shapes = {'cone': shape(cone(P)), 'exponential': shape(expo(P)), 'Pareto, α = 1.5': pareto_shape(a15)}
    for nm, v in shapes.items():
        print(nm, 'Gini %.3f tau3 %.3f tau4 %.3f' % v)
    ky = pd.read_csv(out / 'kylix_fit.csv').set_index('ticker').loc['SPY']
    qu, u, m, al = ky.q_u, ky.u_pct, ky.bulk_mean_pct, ky.alpha_tail

    def kylix(q):
        lo = -m * np.log1p(-(q / qu) * (1 - np.exp(-u / m)))
        hi = u * np.clip(1 - (q - qu) / (1 - qu), 1e-12, 1) ** (-1 / al)
        return np.where(q < qu, lo, hi)

    fig = plt.figure(figsize=(7.2, 4.9))
    p = np.linspace(0, 0.98, 600)
    W = dict(wmax=0.72, scale=0.32)
    Y0, H = 0.56, 0.36                                             # rows: [Y0, Y0 + H] and [0.05, 0.05 + H]
    # (a) same mean, same Gini
    ax = fig.add_axes([0.02, Y0, 0.46, H]); ax.set_axis_off(); ax.set_xlim(-0.8, 6.0); ax.set_ylim(-0.75, 1.1)
    for x0, f, nm, fl in ((0, cone, 'cone', FILL), (1.6, expo, 'exponential', FILL2), (3.2, par, 'Pareto, α = 1.5', FILL)):
        vessel(ax, x0, f(p), p, fill=fl, **W)
        g, t3, t4 = shapes[nm]
        ax.text(x0, -0.08, f'{nm}\nGini {g:.2f}\nτ₃ {t3:.2f}\nτ₄ {abs(t4) if abs(t4) < 5e-3 else t4:.2f}', ha='center', va='top', fontsize=8)
    ax.text(-0.8, 1.08, 'same mean, same Gini', fontsize=9, va='bottom')
    panel_letter(ax, 'a', dx=-0.04, dy=1.0)
    photo(fig, PHOTOS / 'met_rhyton_326622.png', [0.36, Y0 + 0.13, 0.12, 0.24])
    fig.text(0.42, Y0 + 0.12, 'rhyton\n(drinking horn)', ha='center', va='top', fontsize=7, color='#444444')

    # (b) memorylessness
    ax = fig.add_axes([0.54, Y0, 0.44, H]); ax.set_axis_off(); ax.set_xlim(-0.8, 3.6); ax.set_ylim(-0.75, 1.1)
    t = 0.7; pc = 1 - np.exp(-t)                                   # height of the cut
    vessel(ax, 0, expo(p), p, **W)
    ax.plot([-0.75, 0.75], [pc, pc], color=ORG, ls='--', lw=1.4)
    ax.text(0.8, pc, 'cut at\ndepth t', color=ORG, fontsize=8, va='center')
    vessel(ax, 2.3, t + expo(p), p, color='#d9822b', fill='#f2d3b3', **W)
    vessel(ax, 2.3, expo(p), p, ls=':', fill=None, lw=1.4, **W)
    ax.text(0, -0.08, 'exponential\nvessel', ha='center', va='top', fontsize=8)
    ax.text(2.3, -0.08, 'part above the cut,\nstretched: the vessel\n(dotted) plus a\ncylinder of area t', ha='center', va='top', fontsize=8)
    ax.text(-0.8, 1.08, 'memoryless: adding', fontsize=9, va='bottom')
    panel_letter(ax, 'b', dx=-0.04, dy=1.0)

    # (c) the log link
    ax = fig.add_axes([0.02, 0.05, 0.46, H]); ax.set_axis_off(); ax.set_xlim(-0.8, 6.0); ax.set_ylim(-0.75, 1.1)
    vessel(ax, 0.8, par(p), p, **W)
    vessel(ax, 3.2, expo(p) / a15, p, fill=FILL2, wmax=0.72, scale=0.32 * np.sqrt(a15))
    ax.text(0.8, -0.08, 'Pareto rim:\n|r| above u', ha='center', va='top', fontsize=8)
    ax.text(3.2, -0.08, 'its logarithm\nln(|r|/u):\nexponential', ha='center', va='top', fontsize=8)
    ax.text(-0.8, 1.08, 'log link', fontsize=9, va='bottom')
    panel_letter(ax, 'c', dx=-0.04, dy=1.0)

    # (d) the kylix: exponential bowl under a Pareto rim (SPY's fit), beside a real kylix
    ax = fig.add_axes([0.54, 0.05, 0.44, H]); ax.set_axis_off(); ax.set_xlim(-0.8, 3.6); ax.set_ylim(-0.75, 1.1)
    pk = np.linspace(0, 0.999, 1500); hgt = 0.7
    vessel(ax, 2.45, kylix(pk) / kylix(np.array([qu]))[0], pk, height=hgt, wmax=1.1, scale=0.3)
    ax.plot([1.4, 3.55], [qu * hgt] * 2, color=ORG, ls='--', lw=1.0)
    ax.text(3.6, hgt + 0.06, f'rim above the {100 * qu:.1f}th percentile', color=ORG, fontsize=7, va='bottom', ha='right')
    ax.text(2.45, -0.08, "SPY's fitted vessel\nof |r|: exponential\nbowl, Pareto rim", ha='center', va='top', fontsize=8)
    ax.text(-0.8, 1.08, 'the kylix', fontsize=9, va='bottom')
    panel_letter(ax, 'd', dx=-0.04, dy=1.0)
    photo(fig, PHOTOS / 'met_kylix_253033.png', [0.535, 0.20, 0.215, 0.14])
    fig.text(0.6425, 0.19, 'kylix (drinking cup)', ha='center', va='top', fontsize=7, color='#444444')
    fig.savefig(out / 'fig_exponential_vessel.png')
    fig7 = fig

    # ------------------------------------------------------------------ Figure 14
    def gompertz_q(eta, q):                    # Y with hazard eta*exp(y): S(y) = exp(-eta (e^y - 1))
        return np.log1p(-np.log1p(-q) / eta)
    eta = optimize.brentq(lambda e: shape(gompertz_q(e, P))[0] - 0.10, 1e-4, 50)
    gq = lambda q: gompertz_q(eta, q) / gompertz_q(eta, P).mean()
    k = 2.0; wq = lambda q: (-np.log1p(-q)) ** (1 / k) / special.gamma(1 + 1 / k)
    a13 = 1.3; xm13 = (a13 - 1) / a13; pq = lambda q: xm13 * (1 - q) ** (-1 / a13)
    laws = [('all equal', lambda q: np.ones_like(q)), ('Gompertz', gq), ('Weibull, shape 2', wq),
            ('exponential', expo), ('Pareto, α = 1.3', pq), ('one slice\nholds all', None)]
    x = np.linspace(0, 3, 600)
    m_g = gompertz_q(eta, P).mean()                                 # X = Y / m_g has mean 1, hazard m_g eta e^(m_g x)
    hz = [None,
          eta * m_g * np.exp(m_g * x),
          k * (special.gamma(1 + 1 / k)) ** k * x ** (k - 1),
          np.ones_like(x),
          np.where(x >= xm13, a13 / np.maximum(x, 1e-9), 0.0),
          None]
    words = ['every drawdown stops\nat the same depth', 'stopping becomes\never more certain',
             'stopping rises\nwith depth', 'memoryless: the same\nat every depth',
             'deeper drawdowns\nstop less often', 'all but one\nstop at once']

    fig = plt.figure(figsize=(7.2, 5.7))
    for j, (nm, f) in enumerate(laws):
        left = 0.03 + j * 0.162
        ax = fig.add_axes([left, 0.36, 0.14, 0.31]); ax.set_axis_off(); ax.set_xlim(-0.75, 0.75); ax.set_ylim(-0.05, 1.12)
        if f is not None:
            vessel(ax, 0, f(p), p, wmax=0.62, scale=0.32)
            g = pareto_shape(a13)[0] if 'Pareto' in nm else shape(f(P))[0]
            ax.text(0, -0.08, f'Gini {g:.2f}' if j else 'Gini 0', ha='center', va='top', fontsize=8)
            print(nm.replace('\n', ' '), 'Gini %.3f' % g)
        else:
            ax.plot([0, 0], [0, 1], color=LINE, lw=1.6)
            ax.plot([-0.62, 0.62], [1.0, 1.0], color=LINE, lw=1.6); ax.fill_between([-0.62, 0.62], 1.0, 1.03, color=ORG)
            ax.text(0.08, 0.55, 'everything\nin the top\nslice', fontsize=7, va='center')
            ax.text(0, -0.08, 'Gini → 1', ha='center', va='top', fontsize=8)
        ax.text(0, 1.14, nm, ha='center', va='bottom', fontsize=8)
        bx = fig.add_axes([left + 0.015, 0.13, 0.12, 0.15])
        if hz[j] is not None:
            bx.plot(x, np.minimum(hz[j], 6), color='#d9822b', lw=1.6)
        else:
            x_at = 1.0 if j == 0 else 0.0
            bx.plot([0, x_at], [0, 0], color='#d9822b', lw=1.6)
            bx.annotate('', xy=(x_at, 4.8), xytext=(x_at, 0), arrowprops=dict(arrowstyle='-|>', color='#d9822b', lw=1.6))
        bx.set_xlim(0, 3); bx.set_ylim(0, 5); bx.set_xticks([0, 1, 2, 3]); bx.set_yticks([0, 5] if j == 0 else [])
        if j == 0:
            bx.set_ylabel('hazard', fontsize=8)
        bx.set_xlabel('depth', fontsize=8, labelpad=1)
        fig.text(left + 0.075, 0.045, words[j], ha='center', va='top', fontsize=7)
    photo(fig, PHOTOS / 'met_cylinder_jar_548464.png', [0.045, 0.77, 0.11, 0.21])
    fig.text(0.10, 0.765, 'cylindrical jar', ha='center', va='top', fontsize=7, color='#444444')
    photo(fig, PHOTOS / 'met_rhyton_326622.png', [0.69, 0.77, 0.11, 0.21])
    fig.text(0.745, 0.765, 'rhyton (drinking horn)', ha='center', va='top', fontsize=7, color='#444444')
    fig.savefig(out / 'fig_hazard_ladder.png')
    return fig7, fig


if __name__ == '__main__':
    main()
