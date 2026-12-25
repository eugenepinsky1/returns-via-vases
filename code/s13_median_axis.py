"""Section 5, "The Median Axis": the numbers quoted in Section 5.4 and in Remark "The waist".

Usage: python code/s13_median_axis.py [--data data/etf_data] [--out output]
Reads daily log returns (log_returns.csv). Writes median_axis.csv (one row per fund),
median_axis_stability.csv (MAD skewness, MAD kurtosis and excess kurtosis over sub-periods)
and median_axis_benchmarks.csv (Gaussian and Laplace values), and prints the checks quoted in the text:
the identities H = (mu_R - mu_L)/2 = mu - mu_L, and the median absolute deviation and
mean absolute deviation about the median of an equal-weight sector portfolio against the
weighted sums of the funds'.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import integrate, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns
data, out = parse_args(__doc__)
R = load_returns(data)
FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]


def H(x):
    """Mean absolute deviation about the median."""
    return np.abs(x - np.median(x)).mean()


def medad(x):
    """Median absolute deviation about the median (unscaled)."""
    return np.median(np.abs(x - np.median(x)))


def GK(x):
    """MAD skewness and MAD kurtosis of Pinsky and Kundu, as in s10_volume_and_shadow.py."""
    s = np.sort(x); h = len(s) // 2; m = np.median(s); a, b = s[:h], s[-h:]; Hx = np.abs(s - m).mean()
    return (s.mean() - m) / Hx, (np.abs(a - np.median(a)).mean() + np.abs(b - np.median(b)).mean()) / 2 / Hx


rows = []
for f in FUNDS:
    x = R[f].dropna().values; m = np.median(x); mu = x.mean()
    muR, muL = x[x > m].mean(), x[x < m].mean(); G, K = GK(x)
    rows.append(dict(ticker=f, n=len(x), sd_pct=100 * x.std(), mad_mean_pct=100 * np.abs(x - mu).mean(),
                     H_pct=100 * H(x), half_spread_pct=100 * (muR - muL) / 2, es50_dev_pct=100 * (mu - muL),
                     up_half_pct=100 * (muR - m), down_half_pct=100 * (m - muL), medad_pct=100 * medad(x),
                     sd_over_medad=x.std() / medad(x), H_over_medad=H(x) / medad(x), mad_skew=G, mad_kurt=K))
t = pd.DataFrame(rows)
t.round(5).to_csv(out / "median_axis.csv", index=False)
print(t.round(4).to_string(index=False))
print("H vs MAD about mean, largest relative difference:",
      round(float((1 - t.H_pct / t.mad_mean_pct).abs().max()), 5))
print("down-half move / up-half move:", dict(zip(t.ticker, (t.down_half_pct / t.up_half_pct).round(3))))

# subadditivity: equal-weight portfolio of the nine sectors
S = R[FUNDS[1:]].dropna(); p = S.mean(axis=1).values
print("EW sectors: H", round(100 * H(p), 4), "mean of funds' H", round(100 * np.mean([H(S[c].values) for c in S]), 4),
      "| MedAD", round(100 * medad(p), 4), "mean of funds' MedAD", round(100 * np.mean([medad(S[c].values) for c in S]), 4))

# stability over sub-periods: MAD skewness and kurtosis against excess kurtosis
periods = {"1998-2007": ("1998", "2007"), "1998-2012": ("1998", "2012"), "2013-2026": ("2013", "2026"),
           "full": ("1998", "2026")}
st = []
for f in FUNDS:
    for name, (a, b) in periods.items():
        x = R[f].loc[a:b].dropna().values; G, K = GK(x)
        st.append(dict(ticker=f, period=name, n=len(x), mad_skew=G, mad_kurt=K, excess_kurt=stats.kurtosis(x)))
st = pd.DataFrame(st); st.round(5).to_csv(out / "median_axis_stability.csv", index=False)
w = st.pivot(index="ticker", columns="period")
print(w[["mad_kurt", "excess_kurt"]].round(3).to_string())
for col in ("mad_skew", "mad_kurt", "excess_kurt"):
    rng = w[col].loc[:, ["1998-2007", "1998-2012", "2013-2026", "full"]]
    print(col, "largest change across the four periods:", round(float((rng.max(axis=1) - rng.min(axis=1)).max()), 3))

# benchmarks: Gaussian and Laplace (unit scale), from the laws themselves
nd = stats.norm
Hn = np.sqrt(2 / np.pi)                                   # E|Z|, median 0
q1 = nd.ppf(.25); halfH = integrate.quad(lambda z: abs(z - q1) * 2 * nd.pdf(z), -np.inf, 0)[0]
Kn = halfH / Hn
bench = pd.DataFrame([
    dict(law="Gaussian", sd_over_medad=1 / nd.ppf(.75), H_over_medad=Hn / nd.ppf(.75), mad_skew=0.0, mad_kurt=Kn),
    dict(law="Laplace", sd_over_medad=np.sqrt(2) / np.log(2), H_over_medad=1 / np.log(2), mad_skew=0.0, mad_kurt=np.log(2)),
])
bench.round(5).to_csv(out / "median_axis_benchmarks.csv", index=False)
print(bench.round(4).to_string(index=False))
# Laplace check by integration: each half is an exponential law; K = E|Y - ln 2| for Y ~ Exp(1)
print("Laplace K by integration:", round(integrate.quad(lambda y: abs(y - np.log(2)) * np.exp(-y), 0, np.inf)[0], 5))
