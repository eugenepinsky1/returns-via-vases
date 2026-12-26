"""Section 5, "Volume and Shadow": Table 4, Figure 9, and the correlation check of Section 10.

Usage: python code/s10_volume_and_shadow.py [--data data/etf_data] [--out output]
Reads daily adjusted closes (adj_close.csv). Writes volume_and_shadow.csv and fig_shadow.png,
and prints the LaTeX rows of Table 4 and the sector-correlation check of Section 10. Returns are log returns,
except for the Pietra index of gross returns, which uses simple returns.
"""
import sys
from pathlib import Path
from statistics import NormalDist
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_prices
data, out = parse_args(__doc__)
px = load_prices(data)
S, R = px.pct_change().dropna(), np.log(px).diff().dropna()
FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]
mad = lambda x: np.abs(x - x.mean()).mean()


def shape(x):
    s = np.sort(x); h = len(s) // 2; m = np.median(s); a, b = s[:h], s[-h:]; H = np.abs(s - m).mean()
    return (s.mean() - m) / H, (np.abs(a - np.median(a)).mean() + np.abs(b - np.median(b)).mean()) / 2 / H


rows = []
for f in FUNDS:
    x, g = R[f].values, 1 + S[f].values; M = mad(x); G, K = shape(x)
    rows.append(dict(ticker=f, n=len(x), sd_pct=x.std() * 100, mad_pct=M * 100, mad_over_sd=M / x.std(),
                     centroid_over_mad=x.var() / 2 / M**2, pietra_gross_pct=mad(g) / 2 / g.mean() * 100, mad_skew=G, mad_kurt=K))
t = pd.DataFrame(rows); t.round(5).to_csv(out / "volume_and_shadow.csv", index=False); print(t.round(4).to_string())
for r in rows:
    print(f"{r['ticker']} & ${r['sd_pct']:.2f}$ & ${r['mad_pct']:.2f}$ & ${r['mad_over_sd']:.3f}$ & ${r['centroid_over_mad']:.2f}$ & ${r['pietra_gross_pct']:.2f}$ & ${r['mad_skew']:.3f}$ & ${r['mad_kurt']:.3f}$\\\\")

# sector correlations on days sorted by the same day's SPY move and by SPY's volatility over the 21 days before
sec = R[FUNDS[1:]].values; iu = np.triu_indices(9, 1); N = len(sec)
corr = lambda i: np.corrcoef(sec[i].T)[iu].mean()
rng = np.random.default_rng(0); blocks = (rng.integers(0, N, (2000, N // 21 + 1))[:, :, None] + np.arange(21)).reshape(2000, -1)[:, :N] % N
for nm, v in (("same day", R.SPY.abs()), ("previous 21 days", R.SPY.rolling(21).std().shift(1))):
    v = v.values; q = np.nanquantile(v, .9); lo, hi = v <= q, v > q
    d = [corr(b[hi[b]]) - corr(b[lo[b]]) for b in blocks]
    vr = lambda k: R.SPY.values[k].var() / sec[k].var(0).mean()
    print(nm, "corr calm", round(corr(lo), 3), "top 10%", round(corr(hi), 3), "diff 95%", np.percentile(d, [2.5, 97.5]).round(3),
          "SPY var / mean sector var", round(vr(lo), 3), round(vr(hi), 3))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "xtick.labelsize": 8})
nd = NormalDist(); z = np.array([nd.inv_cdf(.5 + (i + .5) / 14000) for i in range(7000)])
dev = lambda f: np.sort(np.abs(R[f].values - R[f].mean()))
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8))
for a, d, name, c, s in zip(ax, (z, dev("SPY"), dev("XLF")), ("Gaussian", "SPY", "Financials (XLF)"), ("#9DB9DC", "#4A4A4A", "#C8501A"), "abc"):
    d = d / d.mean(); v = (d**2).mean(); h = (np.arange(len(d)) + .5) / len(d)
    a.fill_betweenx(h, -d, d, color=c, lw=0); a.plot([-1, -1, 1, 1, -1], [0, 1, 1, 0, 0], "k--", lw=1)
    a.axvline(v / 2, color="k", lw=1.4); a.set(xlim=(-5, 5), ylim=(-.01, 1.03), title=name, yticks=[], xticks=[-4, -2, 0, 2, 4])
    a.set_xlabel("Half-width, in units of MAD")
    for k in ("left", "right", "top"): a.spines[k].set_visible(False)
    a.text(0, 1.1, s, transform=a.transAxes, fontweight="bold", fontsize=11)
    a.text(1.03, .3, f"volume {v:.2f}\ncentroid {v/2:.2f}", transform=a.transAxes, ha="right", va="center", fontsize=7.5); print(name, v, v / 2)
fig.tight_layout(); fig.savefig(out / "fig_shadow.png", dpi=400)
