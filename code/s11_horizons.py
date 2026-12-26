"""Section 13, "Other Horizons": vessels of returns aggregated over h trading days (Table 15, Figure 35).

Usage: python code/s11_horizons.py [--data data/etf_data] [--out output]   (writes horizons.csv and fig_horizons.png)
Each statistic is the average over the h possible starting days of non-overlapping h-day log returns.
Benchmark: the same daily returns shuffled NSH times and aggregated in the same way.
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
R = np.log(load_prices(data)).diff().dropna()
FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]; H = [1, 5, 21, 63]; NSH = 500


def one(x):
    d = x - x.mean(); q = np.sort(d * d); n = len(q); k = max(1, round(.1 * n)); v = q.mean()
    return (2 * np.arange(1, n + 1) - n - 1) @ q / n**2 / v, q[-k:].sum() / q.sum(), np.abs(d).mean() / v**.5, (q * q).mean() / v**2 - 3, v**.5


def agg(r, h):
    c = np.r_[0, np.cumsum(r)]
    return np.mean([one(np.diff(c[o::h])) for o in range(h)], 0)


def hill(x, k):
    s = np.sort(np.abs(x))[::-1]; return 1 / np.mean(np.log(s[:k] / s[k]))


rng = np.random.default_rng(0); rows, sh = [], {}
for f in FUNDS:
    r = R[f].values; act = {h: agg(r, h) for h in H}
    sim = {h: [] for h in H[1:]}
    for _ in range(NSH):
        p = rng.permutation(r)
        for h in H[1:]: sim[h].append(agg(p, h))
    for h in H:
        a = act[h]; s = np.array(sim[h]) if h > 1 else np.array([a]); lo, hi = np.percentile(s, [2.5, 97.5], 0); sh[f, h] = (s.mean(0), lo, hi)
        rows.append(dict(ticker=f, horizon=h, n=len(r) // h, gini=a[0], top10=a[1], mad_over_sd=a[2], excess_kurtosis=a[3], sd_over_sqrt_h=a[4] / h**.5 * 100,
                         gini_shuffled=s.mean(0)[0], gini_sh_lo=lo[0], gini_sh_hi=hi[0], mad_sd_shuffled=s.mean(0)[2], mad_sd_sh_lo=lo[2], mad_sd_sh_hi=hi[2],
                         kurt_shuffled=s.mean(0)[3], share_shuffles_gini_ge=(s[:, 0] >= a[0]).mean(), share_shuffles_ratio_le=(s[:, 2] <= a[2]).mean()))
t = pd.DataFrame(rows); t.round(5).to_csv(out / "horizons.csv", index=False)
pd.set_option("display.width", 250); print(t.round(3).to_string())
print("Hill, largest 5% of |r|: daily and mean over five weekly grids")
for f in FUNDS:
    r = R[f].values; c = np.r_[0, np.cumsum(r)]; w = [np.diff(c[o::5]) for o in range(5)]
    print(f, round(hill(r, round(.05 * len(r))), 2), round(np.mean([hill(x, round(.05 * len(x))) for x in w]), 2))
g = [one(rng.standard_normal(7043 // 63)) for _ in range(20000)]; print("Gaussian, n=111: mean gini, top10, ratio, kurt", np.mean(g, 0)[:4].round(3))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, OR = "#3E6DB0", "#C8501A"; fig, ax = plt.subplots(1, 3, figsize=(9.6, 3.3), width_ratios=[1.25, 1, 1])
nd = NormalDist(); u = np.linspace(0, .999, 1500); z = np.array([nd.inv_cdf(.5 + p / 2) for p in u]); a = ax[0]; c = np.r_[0, np.cumsum(R.SPY.values)]
for j, (h, nm) in enumerate(zip(H, ("day", "week", "month", "quarter"))):
    d = np.concatenate([x - x.mean() for x in (np.diff(c[o::h]) for o in range(h))]); d = np.sort(np.abs(d)); d = d / np.sqrt((d**2).mean()); y = (np.arange(len(d)) + .5) / len(d); x0 = 7 * j
    a.fill_betweenx(y, x0 - np.minimum(d, 3.2), x0 + np.minimum(d, 3.2), color="#DCE6F2", lw=0)
    for s in (-1, 1): a.plot(x0 + s * np.minimum(d, 3.2), y, color="#1A1A1A", lw=1.2); a.plot(x0 + s * z[z <= 3.2], u[z <= 3.2], color=BLUE, lw=1, ls="--")
    a.text(x0, -.06, nm, ha="center", va="top")
a.set(ylim=(-.02, 1.03), xticks=[], yticks=[0, .5, 1], ylabel="Rank (calmest = 0)", title="SPY's vessel, equal variance"); a.spines["bottom"].set_visible(False)
for a, k, key, ref, ti in ((ax[1], 0, "gini", 2 / np.pi, "Gini of squared returns"), (ax[2], 2, "mad_over_sd", np.sqrt(2 / np.pi), "MAD / standard deviation")):
    xs = np.arange(4)
    for f in FUNDS[::-1]:
        y = t[t.ticker == f][key].values; a.plot(xs, y, color={"SPY": "#1A1A1A", "XLF": OR}.get(f, "#BDBDBD"), lw=2 if f in ("SPY", "XLF") else 1, marker="o" if f in ("SPY", "XLF") else None, ms=4,
                                            label={"SPY": "SPY", "XLF": "XLF", "XLB": "eight other funds"}.get(f), zorder=4 if f in ("SPY", "XLF") else 2)
    m = np.array([[sh["SPY", h][q][k] for h in H] for q in range(3)])
    a.fill_between(xs, m[1], m[2], color=BLUE, alpha=.2, lw=0, label="SPY shuffled, 95%", zorder=1); a.axhline(ref, color=BLUE, ls="--", lw=1.2, label="Gaussian")
    a.set(xticks=xs, xticklabels=["day", "week", "month", "quarter"], title=ti); a.grid(axis="y", color="#E6E6E6", lw=.6); a.set_axisbelow(True)
for a, s in zip(ax, "abc"): a.text(-.08, 1.06, s, transform=a.transAxes, fontweight="bold", fontsize=11)
hd, lb = ax[1].get_legend_handles_labels(); fig.tight_layout(rect=(0, .08, 1, 1)); fig.legend(hd, lb, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
fig.savefig(out / "fig_horizons.png", dpi=350)
