"""Section 4.1: the vessel reading (Figure 1, fig_intro_cylinders), drawn for returns, with
photographs from The Metropolitan Museum of Art's Open Access collection (public domain).

Usage: python code/s17_reading.py [--data data/etf_data] [--out output]
Reads daily log returns (log_returns.csv) and the photographs met_cylinder_vase_547424.png
(Met 01.4.86) and met_kylix_253033.png (Met 29.131.6) in figures/photos/ beside the code folder.
Writes fig_intro_cylinders.png and prints the Gini coefficients of the vessels drawn.
"""
import sys
from pathlib import Path
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns, set_style, panel_letter, gini, ORG

PHOTOS = Path(__file__).resolve().parent.parent / 'figures' / 'photos'
LINE, FILL = '#1f4e8c', '#dce6f2'


def photo(fig, path, rect):
    import matplotlib.image as mpimg
    ax = fig.add_axes(rect); ax.imshow(mpimg.imread(path)); ax.set_axis_off()


def main():
    data, out = parse_args(__doc__)
    r = load_returns(data)['SPY'].values
    a = np.sort(np.abs(r)) / np.sqrt(np.mean(r ** 2))           # half-width |r| / RMS, calmest to most volatile
    n = len(a); h = (np.arange(1, n + 1) - 0.5) / n
    g_spy = gini(r ** 2)
    p = np.linspace(0.0005, 0.995, 800)
    z = stats.norm.ppf(0.5 + p / 2)                              # quantile of |Z|, RMS 1
    g_gauss = 2 / np.pi                                          # Gini of chi-squared with one degree of freedom
    print('Gini SPY %.3f, Gaussian %.3f' % (g_spy, g_gauss))

    plt = set_style()
    fig = plt.figure(figsize=(7.2, 3.0))

    # (a) slices of a record: ten slices, one per decile of SPY's days, area = mean squared return
    ax = fig.add_axes([0.0, 0.08, 0.27, 0.82]); ax.set_axis_off(); ax.set_xlim(-1.6, 1.9); ax.set_ylim(-0.35, 11.6)
    dec = np.array_split(np.sort(r ** 2) / np.mean(r ** 2), 10)
    rad = np.sqrt([d.mean() for d in dec]); rad = 0.95 * rad / rad.max()
    rad = np.maximum(rad, 0.06)
    from matplotlib.patches import Ellipse, Rectangle
    for k, rk in enumerate(rad):
        y0 = k * 1.05; col = '#f2c9a0' if k == 6 else FILL; ec = ORG if k == 6 else LINE
        ax.add_patch(Rectangle((-rk, y0), 2 * rk, 0.85, facecolor=col, edgecolor='none', zorder=2 * k))
        ax.add_patch(Ellipse((0, y0), 2 * rk, 0.35 * rk + 0.05, facecolor=col, edgecolor=ec, lw=0.8, zorder=2 * k))
        ax.plot([-rk, -rk], [y0, y0 + 0.85], color=ec, lw=0.8, zorder=2 * k + 1)
        ax.plot([rk, rk], [y0, y0 + 0.85], color=ec, lw=0.8, zorder=2 * k + 1)
        ax.add_patch(Ellipse((0, y0 + 0.85), 2 * rk, 0.35 * rk + 0.05, facecolor=col, edgecolor=ec, lw=0.8, zorder=2 * k + 1))
    ax.annotate('one slice = one\ntenth of the days', xy=(rad[6], 6 * 1.05 + 0.45), xytext=(1.0, 4.6), fontsize=7,
                arrowprops=dict(arrowstyle='-', color='#6B6B6B', lw=0.6), va='center')
    ax.annotate('area = mean\nsquared return', xy=(rad[9] * 0.7, 9 * 1.05 + 1.0), xytext=(1.0, 8.6), fontsize=7,
                arrowprops=dict(arrowstyle='-', color='#6B6B6B', lw=0.6), va='center')
    ax.annotate('', xy=(-1.35, 10.4), xytext=(-1.35, 0), arrowprops=dict(arrowstyle='->', color='#1a1a1a', lw=0.8))
    ax.text(-1.5, 5.2, 'calmest to most volatile day', rotation=90, fontsize=7, ha='right', va='center')
    ax.text(0.15, -0.3, 'volume = realized variance', fontsize=7, ha='center', va='top')
    ax.text(-1.15, 11.6, 'slices of a record', fontsize=8, va='top', ha='left')
    panel_letter(ax, 'a', dx=0.0, dy=0.955)

    def vessel(left, w, hh, title, sub, let):
        ax = fig.add_axes([left, 0.20, 0.13, 0.66]); ax.set_xlim(-4.3, 4.3); ax.set_ylim(0, 1.0); ax.set_axis_off()
        ax.fill_betweenx(hh, -w, w, color=FILL, lw=0); ax.plot(w, hh, color=LINE, lw=1.2); ax.plot(-w, hh, color=LINE, lw=1.2)
        ax.plot([-w[-1], w[-1]], [hh[-1]] * 2, color=LINE, lw=1.2)
        ax.text(-4.3, 1.02, title, fontsize=8, va='bottom', ha='left')
        ax.text(0, -0.03, sub, fontsize=7, va='top', ha='center')
        panel_letter(ax, let, dx=-0.15, dy=1.02)

    hh = np.linspace(0, 0.995, 200)
    vessel(0.31, np.ones_like(hh), hh, 'cylinder', 'Gini 0: every day\nequally volatile', 'b')
    photo(fig, PHOTOS / 'met_cylinder_vase_547424.png', [0.445, 0.33, 0.075, 0.40])
    fig.text(0.4825, 0.31, 'cylinder vase', ha='center', va='top', fontsize=7, color='#444444')
    vessel(0.555, z, p, 'Gaussian returns', f'Gini {g_gauss:.2f}', 'c')
    keep = h <= 0.995
    vessel(0.735, a[keep], h[keep], 'SPY, 1998\u20132026', f'Gini {g_spy:.2f}: a thin stem\nunder a wide rim', 'd')
    photo(fig, PHOTOS / 'met_kylix_253033.png', [0.865, 0.48, 0.12, 0.23])
    fig.text(0.925, 0.46, 'kylix', ha='center', va='top', fontsize=7, color='#444444')
    fig.savefig(out / 'fig_intro_cylinders.png')
    return fig


if __name__ == '__main__':
    main()
