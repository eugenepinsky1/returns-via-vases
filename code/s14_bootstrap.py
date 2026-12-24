"""Appendix C: block-bootstrap intervals for the shape statistics of Sections 5.1 and 5.3 (Table A3).

Usage: python code/s14_bootstrap.py [--data data/etf_data] [--out output] [--reps 2000]
Reads daily log returns (log_returns.csv). Resamples blocks of 21 consecutive trading days,
the same blocks for every fund so that the funds' dependence on one another is kept, with
2000 resamples (seed 0), and takes percentile 95% intervals. Writes bootstrap_intervals.csv
(one row per fund and statistic), bootstrap_contrasts.csv (the comparisons made in the text)
and prints the LaTeX rows of Table A3.
Statistics: Gini coefficient and top-1% share of squared returns (as s02), MAD/sigma (MAD about the mean), MAD skewness G, MAD kurtosis K (Pinsky and Kundu),
sigma/MedAD and H/MedAD (H: mean absolute deviation about the median; MedAD: median absolute
deviation about the median).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns

reps = 2000
if "--reps" in sys.argv:
    i = sys.argv.index("--reps"); reps = int(sys.argv[i + 1]); del sys.argv[i:i + 2]
data, out = parse_args(__doc__)
FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]
R = load_returns(data)[FUNDS].dropna()
X = R.values  # days x funds
N, F = X.shape
LN2, KG = np.log(2), 0.5931  # Laplace and Gaussian MAD kurtosis (s13_median_axis.py)


def stats(A):
    """Shape statistics of each column of A (days x funds); returns dict of arrays of length F."""
    S = np.sort(A, axis=0); n = S.shape[0]; h = n // 2
    mu, sd = A.mean(0), A.std(0)
    m = np.median(S, axis=0)
    dev = np.abs(A - m); H = dev.mean(0); medad = np.median(dev, axis=0)
    lo, hi = S[:h], S[-h:]
    HL = np.abs(lo - np.median(lo, axis=0)).mean(0); HR = np.abs(hi - np.median(hi, axis=0)).mean(0)
    Q = np.sort(A**2, axis=0); i = np.arange(1, n + 1)[:, None]
    gini = 2 * (i * Q).sum(0) / (n * Q.sum(0)) - (n + 1) / n   # as common.gini and common.topshare, of squared returns
    k = int(round(0.01 * n)); top1 = Q[-k:].sum(0) / Q.sum(0)
    return dict(gini_r2=gini, top1_share=top1, mad_over_sd=np.abs(A - mu).mean(0) / sd, mad_skew=(mu - m) / H, mad_kurt=(HL + HR) / 2 / H,
                sd_over_medad=sd / medad, H_over_medad=H / medad)


est = stats(X)
rng = np.random.default_rng(0)
B = 21; nb = N // B + 1
boot = {k: np.empty((reps, F)) for k in est}
for r in range(reps):
    idx = ((rng.integers(0, N, nb)[:, None] + np.arange(B)) % N).ravel()[:N]  # circular moving blocks
    s = stats(X[idx])
    for k in s: boot[k][r] = s[k]

rows = []
for k in est:
    lo, hi = np.percentile(boot[k], [2.5, 97.5], axis=0)
    for j, f in enumerate(FUNDS):
        rows.append(dict(ticker=f, statistic=k, estimate=est[k][j], lo95=lo[j], hi95=hi[j]))
iv = pd.DataFrame(rows); iv.round(5).to_csv(out / "bootstrap_intervals.csv", index=False)

# the comparisons made in the text: estimate and 95% interval of a difference, and the share of
# resamples in which it has the sign of the estimate
J = {f: j for j, f in enumerate(FUNDS)}
sectors = FUNDS[1:]


def contrast(name, e, b):
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(comparison=name, estimate=e, lo95=lo, hi95=hi, share_same_sign=np.mean(np.sign(b) == np.sign(e)))


C = []
others = [f for f in sectors if f != "XLF"]
g = "gini_r2"
C.append(contrast("Gini: SPY minus highest sector but XLF", est[g][J["SPY"]] - max(est[g][J[f]] for f in others),
                  boot[g][:, J["SPY"]] - boot[g][:, [J[f] for f in others]].max(1)))
C.append(contrast("Gini: XLF minus SPY", est[g][J["XLF"]] - est[g][J["SPY"]], boot[g][:, J["XLF"]] - boot[g][:, J["SPY"]]))
ms = "mad_over_sd"
others = [f for f in sectors if f != "XLF"]
C.append(contrast("MAD/sd: lowest other sector minus XLF", min(est[ms][J[f]] for f in others) - est[ms][J["XLF"]],
                  boot[ms][:, [J[f] for f in others]].min(1) - boot[ms][:, J["XLF"]]))
C.append(contrast("MAD/sd: lowest sector but XLF minus SPY", min(est[ms][J[f]] for f in others) - est[ms][J["SPY"]],
                  boot[ms][:, [J[f] for f in others]].min(1) - boot[ms][:, J["SPY"]]))
C.append(contrast("MAD/sd: SPY minus XLF", est[ms][J["SPY"]] - est[ms][J["XLF"]], boot[ms][:, J["SPY"]] - boot[ms][:, J["XLF"]]))
for f in FUNDS:
    C.append(contrast(f"MAD/sd: Laplace 0.7071 minus {f}", 1 / np.sqrt(2) - est[ms][J[f]], 1 / np.sqrt(2) - boot[ms][:, J[f]]))
for f in FUNDS:
    C.append(contrast(f"G: {f}", est["mad_skew"][J[f]], boot["mad_skew"][:, J[f]]))
for f in FUNDS:
    C.append(contrast(f"K: {f} minus Gaussian 0.593", est["mad_kurt"][J[f]] - KG, boot["mad_kurt"][:, J[f]] - KG))
    C.append(contrast(f"K: {f} minus Laplace ln 2", est["mad_kurt"][J[f]] - LN2, boot["mad_kurt"][:, J[f]] - LN2))
top = ["XLF", "SPY", "XLK"]; rest = [f for f in FUNDS if f not in top]
for k in ("mad_kurt", "sd_over_medad", "H_over_medad"):
    e = min(est[k][J[f]] for f in top) - max(est[k][J[f]] for f in rest)
    b = boot[k][:, [J[f] for f in top]].min(1) - boot[k][:, [J[f] for f in rest]].max(1)
    C.append(contrast(f"{k}: lowest of XLF, SPY, XLK minus highest of the rest", e, b))
ct = pd.DataFrame(C); ct.round(5).to_csv(out / "bootstrap_contrasts.csv", index=False)
print(ct.round(4).to_string(index=False))

fmt = dict(gini_r2=3, mad_over_sd=3, mad_skew=3, mad_kurt=3, sd_over_medad=2, H_over_medad=2)
for f in FUNDS:
    est_c, int_c = [], []
    for k, d in fmt.items():
        r = iv[(iv.ticker == f) & (iv.statistic == k)].iloc[0]
        est_c.append(f"${r.estimate:.{d}f}$"); int_c.append(f"\\scriptsize[${r.lo95:.{d}f}$, ${r.hi95:.{d}f}$]")
    print(f"{f} & " + " & ".join(est_c) + r"\\")
    print(" & " + " & ".join(int_c) + (r"\\[2pt]" if f != FUNDS[-1] else r"\\"))
