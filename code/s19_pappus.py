"""Section 5.1: Pappus's two theorems illustrated on a cone (Figure 5, fig_pappus).

Usage: python code/s19_pappus.py [--out output]
(a) Surface area: the slant segment of a cone, of length s, has its centroid at distance r/2 from the
axis; rotated, the centroid travels 2*pi*(r/2), so the lateral area is 2*pi*(r/2)*s = pi*r*s.
(b) Volume: the right triangle of legs r and h, of area r*h/2, has its centroid at distance r/3;
rotated, the centroid travels 2*pi*(r/3), so the volume is 2*pi*(r/3)*(r*h/2) = pi*r^2*h/3.
No data are read. The --data argument is accepted and ignored.
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, set_style, panel_letter, ORG, BLUE

R_, H_ = 1.0, 1.6          # cone radius and height
E = 0.28                   # vertical squash of circles drawn in perspective


def ellipse(ax, y, a, **kw):
    """Circle of radius a about the vertical axis at height y, drawn in perspective; back half dashed."""
    t = np.linspace(0, np.pi, 100)
    ax.plot(a * np.cos(t), y + E * a * np.sin(t), ls=(0, (2, 2)), **kw)       # back
    ax.plot(a * np.cos(t), y - E * a * np.sin(t), ls='-', **kw)               # front


def cone(ax):
    ax.fill([-R_, 0, R_] + list(R_ * np.cos(np.linspace(0, -np.pi, 60))),
            [0, H_, 0] + list(-E * R_ * np.sin(np.linspace(0, np.pi, 60))), color='#eef2f7', lw=0, zorder=0)
    ax.plot([-R_, 0, R_], [0, H_, 0], color='#9a9a9a', lw=0.9)
    ellipse(ax, 0, R_, color='#9a9a9a', lw=0.9)
    ax.plot([0, 0], [-0.45, H_ + 0.25], color='#1a1a1a', lw=0.8, ls=(0, (6, 3)))
    ax.text(0.04, H_ + 0.22, 'axis', fontsize=7, va='top')
    ax.set_xlim(-1.35, 1.95); ax.set_ylim(-0.5, H_ + 0.3); ax.set_aspect('equal'); ax.axis('off')


def main():
    _, out = parse_args(__doc__)
    plt = set_style()
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), layout='constrained')

    ax = axs[0]; cone(ax)
    ax.plot([0, R_], [H_, 0], color=ORG, lw=2.6, solid_capstyle='round')
    cx, cy = R_ / 2, H_ / 2
    ellipse(ax, cy, cx, color=ORG, lw=0.9)
    ax.plot(cx, cy, 'o', ms=6, mfc=ORG, mec='white', zorder=5)
    ax.annotate('', xy=(cx, cy - 0.1), xytext=(0, cy - 0.1), arrowprops=dict(arrowstyle='<->', lw=0.7))
    ax.text(cx / 2, cy - 0.13, r'$r/2$', ha='center', va='top', fontsize=8)
    ax.text(0.68, 1.05, 'curve: slant side,\nlength $s$', fontsize=8, color=ORG)
    ax.text(0.98, 0.5, 'centroid travels\n$2\\pi\\cdot r/2$', fontsize=8)
    ax.annotate('', xy=(0, -0.3), xytext=(R_, -0.3), arrowprops=dict(arrowstyle='<->', lw=0.7))
    ax.text(R_ / 2, -0.33, '$r$', ha='center', va='top', fontsize=8)
    ax.set_title('Surface area = length × path of centroid\n' r'$=s\cdot2\pi\frac{r}{2}=\pi rs$, the side of the cone', fontsize=9)
    panel_letter(ax, 'a', dx=-0.02, dy=1.17)

    ax = axs[1]; cone(ax)
    ax.fill([0, R_, 0], [0, 0, H_], color=BLUE, alpha=0.55, lw=0)
    ax.plot([0, R_, 0, 0], [0, 0, H_, 0], color='#1f4e8c', lw=1.2)
    cx, cy = R_ / 3, H_ / 3
    ellipse(ax, cy, cx, color='#1f4e8c', lw=0.9)
    ax.plot(cx, cy, 'o', ms=6, mfc='white', mec='#1f4e8c', mew=1.3, zorder=5)
    ax.text(0.62, 1.05, 'region: right triangle,\narea $rh/2$', fontsize=8, color='#1f4e8c')
    ax.text(0.98, 0.42, 'centroid at $r/3$\ntravels $2\\pi\\cdot r/3$', fontsize=8)
    ax.annotate('', xy=(-0.25, 0), xytext=(-0.25, H_), arrowprops=dict(arrowstyle='<->', lw=0.7))
    ax.text(-0.3, H_ / 2, '$h$', ha='right', va='center', fontsize=8)
    ax.annotate('', xy=(0, -0.3), xytext=(R_, -0.3), arrowprops=dict(arrowstyle='<->', lw=0.7))
    ax.text(R_ / 2, -0.33, '$r$', ha='center', va='top', fontsize=8)
    ax.set_title('Volume = area × path of centroid\n' r'$=\frac{rh}{2}\cdot2\pi\frac{r}{3}=\frac{1}{3}\pi r^2h$, the cone', fontsize=9)
    panel_letter(ax, 'b', dx=-0.02, dy=1.17)
    # Shows: Pappus's theorems on a cone: (a) slant side rotated about the axis sweeps the lateral surface, area pi*r*s; (b) right triangle rotated sweeps the solid cone, volume pi*r^2*h/3.
    # Methods:
    # 1. A cone of radius r and height h drawn in perspective, circles as ellipses with their back halves dashed.
    # 2. (a) The slant side, with its centroid at its midpoint, distance r/2 from the axis, and the circle the centroid travels.
    # 3. (b) The right triangle with legs r and h, with its centroid at distance r/3 from the axis, and the circle it travels.
    fig.savefig(out / 'fig_pappus.png')
    return fig


if __name__ == '__main__':
    main()
