"""Section 5.5, "Shape: L-Moments", and Section 5.6, "Shape Year by Year": Figure 16 and Table A4.

Usage: python code/s15_lmoments.py [--data data/etf_data] [--out output]
Reads daily log returns (log_returns.csv). Writes
  lmoments_full.csv       L-scale lambda_2, lambda_2/sigma, L-skewness tau_3 and L-kurtosis tau_4 of signed
                          daily returns, with the bounds H/2 <= lambda_2 <= MAD <= sigma and lambda_2 <= sigma/sqrt(3)
  lmoments_bootstrap.csv  95% block-bootstrap intervals for lambda_2/sigma, tau_3 and tau_4 (21-day blocks common
                          to all funds, 2000 resamples, seed 0), and for tau_4 after removing each year's volatility
  annual_shape.csv        MAD skewness G, MAD kurtosis K, tau_3, tau_4 and volatility of each fund in each calendar
                          year with at least 200 trading days, and a within-year block-bootstrap standard error of tau_4
  lmoments_standardized.csv  tau_4 and K of the full sample and of returns divided by their own year's volatility
and fig_annual_shape.png, and prints the counts quoted in the text.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns
data, out = parse_args(__doc__)
FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]
SECT = FUNDS[1:]
R = load_returns(data)[FUNDS].dropna()
X = R.values; N = len(X)


def lmom(A):
    """Sample L-scale and L-moment ratios (unbiased probability-weighted moments) of each column of A."""
    A = np.sort(np.atleast_2d(A.T).T, axis=0); n = A.shape[0]; i = np.arange(1, n + 1)[:, None]
    b0 = A.mean(0)
    b1 = ((i - 1) / (n - 1) * A).mean(0)
    b2 = ((i - 1) * (i - 2) / ((n - 1) * (n - 2)) * A).mean(0)
    b3 = ((i - 1) * (i - 2) * (i - 3) / ((n - 1) * (n - 2) * (n - 3)) * A).mean(0)
    l2 = 2 * b1 - b0; l3 = 6 * b2 - 6 * b1 + b0; l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
    return l2, l3 / l2, l4 / l2


def GK(A):
    """MAD skewness and kurtosis of each column (Pinsky and Kundu), as in s13_median_axis.py."""
    S = np.sort(np.atleast_2d(A.T).T, axis=0); h = S.shape[0] // 2; m = np.median(S, axis=0)
    H = np.abs(S - m).mean(0); lo, hi = S[:h], S[-h:]
    K = (np.abs(lo - np.median(lo, axis=0)).mean(0) + np.abs(hi - np.median(hi, axis=0)).mean(0)) / 2 / H
    return (S.mean(0) - m) / H, K


# full sample, with the bounds of the ladder
l2, t3, t4 = lmom(X); sd = X.std(0); mad = np.abs(X - X.mean(0)).mean(0); H = np.abs(X - np.median(X, 0)).mean(0)
full = pd.DataFrame(dict(ticker=FUNDS, l2_pct=100 * l2, sd_pct=100 * sd, l2_over_sd=l2 / sd, tau3=t3, tau4=t4,
                         half_H_le_l2=H / 2 <= l2, l2_le_mad=l2 <= mad, l2_le_sd_over_sqrt3=l2 <= sd / np.sqrt(3)))
full.round(5).to_csv(out / "lmoments_full.csv", index=False)
print(full.round(4).to_string(index=False))
print("Gaussian: l2/sd", round(1 / np.sqrt(np.pi), 4), "tau4", round(30 / np.pi * np.arctan(np.sqrt(2)) - 9, 4),
      "| Laplace: l2/sd", round(0.75 / np.sqrt(2), 4), "tau4", round(1 / (3 * np.sqrt(2)), 4))

# returns divided by their own calendar year's standard deviation (after removing the year's mean)
yr = R.index.year
Z = R.groupby(yr).transform(lambda s: (s - s.mean()) / s.std()).values
_, _, t4z = lmom(Z); _, Kz = GK(Z); _, Kf = GK(X)
stdz = pd.DataFrame(dict(ticker=FUNDS, tau4=t4, tau4_year_standardized=t4z, K=Kf, K_year_standardized=Kz))
stdz.round(5).to_csv(out / "lmoments_standardized.csv", index=False)
print(stdz.round(3).to_string(index=False))

# block bootstrap, same blocks for all funds
rng = np.random.default_rng(0); B = 21; nb = N // B + 1; reps = 2000
bs = {k: np.empty((reps, len(FUNDS))) for k in ("l2_over_sd", "tau3", "tau4", "tau4_year_standardized")}
for r in range(reps):
    idx = ((rng.integers(0, N, nb)[:, None] + np.arange(B)) % N).ravel()[:N]
    a, b, c = lmom(X[idx]); bs["l2_over_sd"][r] = a / X[idx].std(0); bs["tau3"][r] = b; bs["tau4"][r] = c
    bs["tau4_year_standardized"][r] = lmom(Z[idx])[2]
est = dict(l2_over_sd=l2 / sd, tau3=t3, tau4=t4, tau4_year_standardized=t4z)
rows = []
for k, e in est.items():
    lo, hi = np.percentile(bs[k], [2.5, 97.5], axis=0)
    for j, f in enumerate(FUNDS):
        rows.append(dict(ticker=f, statistic=k, estimate=e[j], lo95=lo[j], hi95=hi[j]))
bt = pd.DataFrame(rows); bt.round(5).to_csv(out / "lmoments_bootstrap.csv", index=False)
J = {f: j for j, f in enumerate(FUNDS)}
for k in ("tau4", "tau4_year_standardized"):
    d = bs[k][:, J["XLF"]] - bs[k][:, J["SPY"]]; e = est[k][J["XLF"]] - est[k][J["SPY"]]
    print(k, "XLF minus SPY", round(e, 4), "95%", np.percentile(d, [2.5, 97.5]).round(4), "share > 0", round(np.mean(d > 0), 4))
top = [J[f] for f in ("XLF", "SPY", "XLK")]; rest = [J[f] for f in FUNDS if f not in ("XLF", "SPY", "XLK")]
d = bs["tau4"][:, top].min(1) - bs["tau4"][:, rest].max(1); e = est["tau4"][top].min() - est["tau4"][rest].max()
print("tau4: lowest of XLF, SPY, XLK minus highest of the rest", round(e, 4), np.percentile(d, [2.5, 97.5]).round(4))
for j, f in enumerate(FUNDS):  # LaTeX rows of Table A4: estimates, then intervals
    print(f"{f} & " + " & ".join(f"${est[k][j]:.3f}$" for k in est) + r"\\")
    print(" & " + " & ".join(f"\\scriptsize[${np.percentile(bs[k][:, j], 2.5):.3f}$, ${np.percentile(bs[k][:, j], 97.5):.3f}$]" for k in est)
          + (r"\\[2pt]" if f != FUNDS[-1] else r"\\"))

# year by year
ann = []
rng2 = np.random.default_rng(1)
for y in sorted(set(yr)):
    A = X[yr == y]; n = len(A)
    if n < 200: continue
    _, a3, a4 = lmom(A); g, k = GK(A)
    se = np.std([lmom(A[((rng2.integers(0, n, n // B + 1)[:, None] + np.arange(B)) % n).ravel()[:n]])[2] for _ in range(300)], axis=0)
    for j, f in enumerate(FUNDS):
        ann.append(dict(year=y, ticker=f, n=n, vol_pct=100 * A[:, j].std() * np.sqrt(252), G=g[j], K=k[j], tau3=a3[j], tau4=a4[j], tau4_se=se[j]))
ann = pd.DataFrame(ann); ann.round(5).to_csv(out / "annual_shape.csv", index=False)
P = ann.pivot(index="year", columns="ticker")
print("years:", P.index.min(), "-", P.index.max(), len(P))
for c in ("tau4", "K", "tau3", "G"):
    d = P[c]["SPY"] - P[c][SECT].median(axis=1); top_ = P[c]["SPY"] > P[c][SECT].max(axis=1)
    print(c, "SPY above sector median in", int((d > 0).sum()), "years; above every sector in", int(top_.sum()))
print("median within-year standard error of tau4:", round(float(ann.tau4_se.median()), 3))
print("median annual tau4 by fund:", P["tau4"].median().round(3).to_dict())
print("rank correlations over fund-years: K~tau4", round(stats.spearmanr(ann.K, ann.tau4).statistic, 3),
      " G~tau3", round(stats.spearmanr(ann.G, ann.tau3).statistic, 3))
s = P.xs("SPY", axis=1, level=1)
print("SPY across years: corr(volatility, tau4)", round(np.corrcoef(s.vol_pct, s.tau4)[0, 1], 3))
print(s[["vol_pct", "tau4", "K"]].loc[[2008, 2017, 2020, 2022]].round(3).to_string())

# figure
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
years = P.index.values
fig, ax = plt.subplots(1, 3, figsize=(7.05, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1.25, 1]), layout="constrained")
for a, c, ref, lab in ((ax[0], "tau4", (0.1226, 0.2357), "L-kurtosis $\\tau_4$"), (ax[1], "K", (0.5931, 0.6931), "MAD kurtosis $K$")):
    a.fill_between(years, P[c][SECT].min(axis=1), P[c][SECT].max(axis=1), color="#c9c9c9", lw=0)
    a.plot(years, P[c][SECT].median(axis=1), color="#7a7a7a", lw=1)
    a.plot(years, P[c]["SPY"], color="#1a1a1a", lw=1.4, marker="o", ms=2.5)
    a.axhline(ref[0], color="#4a7ab5", lw=0.9, ls=":"); a.axhline(ref[1], color="#4a7ab5", lw=0.9, ls="--")
    a.set(xlabel="Calendar year", ylabel=lab, xlim=(years[0] - 1, years[-1] + 1))
yy = np.arange(len(FUNDS))[::-1]
order = np.argsort(-t4)
for pos, j in zip(yy, order):
    col = "#c8551b" if FUNDS[j] == "XLF" else ("#1a1a1a" if FUNDS[j] == "SPY" else "#7a7a7a")
    ax[2].plot([t4z[j], t4[j]], [pos, pos], color=col, lw=1)
    ax[2].plot(t4[j], pos, "o", color=col, ms=4); ax[2].plot(t4z[j], pos, "o", mfc="white", mec=col, ms=4)
ax[2].set_yticks(yy, [FUNDS[j] for j in order]); ax[2].set_xlabel("L-kurtosis $\\tau_4$, full sample")
ax[2].set_xlim(0.155, 0.31)
handles = [Line2D([], [], color="#1a1a1a", lw=1.4, marker="o", ms=2.5, label="SPY"),
           Line2D([], [], color="#7a7a7a", lw=1, label="sectors, median"),
           Patch(color="#c9c9c9", label="sectors, range"),
           Line2D([], [], color="#4a7ab5", lw=0.9, ls=":", label="Gaussian"),
           Line2D([], [], color="#4a7ab5", lw=0.9, ls="--", label="Laplace"),
           Line2D([], [], color="#7a7a7a", marker="o", ls="none", ms=4, label="(c) as observed"),
           Line2D([], [], color="#7a7a7a", marker="o", mfc="white", ls="none", ms=4, label="(c) each year's volatility removed")]
fig.legend(handles=handles, loc="outside lower center", ncols=4, fontsize=7, handlelength=1.6, columnspacing=1.2)
for a, s_ in zip(ax, "abc"):
    a.text(-0.16 if s_ != "c" else -0.27, 1.03, s_, transform=a.transAxes, fontweight="bold", fontsize=10)
fig.savefig(out / "fig_annual_shape.png", dpi=400)
