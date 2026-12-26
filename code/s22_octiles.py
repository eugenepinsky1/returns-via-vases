"""Section 5.4, Remark "The median axis from octiles": the quadrature rules of Kundu, Kaur and Pinsky
(2026) applied to the ten funds (Table 8), and the Markov bound on days far from the median axis.

Usage: python code/s22_octiles.py [--data data/etf_data] [--out output]
Reads daily log returns (log_returns.csv), in per cent. For each fund, with octiles O_i = Q(i/8)
(numpy's default linear interpolation), computes the exact H (mean absolute deviation about the median),
G = (mean - median)/H and K = (H_L + H_R)/(2H) (halves split at the median, each about its own median),
and their midpoint, rectangle and C-Trapezoid approximations from the octiles:
  midpoint:   H = (O6 - O2)/2;  G = Galton skewness;  K = [(O7-O1) - (O5-O3)] / [2 (O6-O2)]
  rectangles: H = [(O5-O3) + (O6-O2) + (O7-O1)]/8, G and K as in that paper's Tables 5 and 6
  C-Trapezoid: H = [3(O7-O1) - 2(O6-O2) + 3(O5-O3)]/8, mu = [3(O7+O1) - 2(O6+O2) + 3(O5+O3)]/8,
              G = (mu - O4)/H, K = [3(O7-O1) - 3(O6-O2) + (O5-O3)] / [3(O7-O1) - 2(O6-O2) + 3(O5-O3)]
It also writes the cubic end points C_L(0) = 4O1 - 6O2 + 4O3 - O4 and C_R(1) = -O4 + 4O5 - 6O6 + 4O7, the
share of days outside them, and the share of days at least 3H from the median (Markov bound 1/3).
Writes octiles.csv and table_octiles.tex (rows of Table 8); prints the Gaussian and Laplace values.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_returns, latex_num

FUNDS = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLV", "XLU", "XLY"]


def rules(O):
    O1, O2, O3, O4, O5, O6, O7 = O
    h_mid = (O6 - O2) / 2
    h_rect = ((O5 - O3) + (O6 - O2) + (O7 - O1)) / 8
    h_ct = (3 * (O7 - O1) - 2 * (O6 - O2) + 3 * (O5 - O3)) / 8
    mu_ct = (3 * (O7 + O1) - 2 * (O6 + O2) + 3 * (O5 + O3)) / 8
    g_mid = ((O6 - O4) - (O4 - O2)) / (O6 - O2)
    g_rect = ((O7 + O1) + (O6 + O2) + (O5 + O3) - 6 * O4) / ((O7 - O1) + (O6 - O2) + (O5 - O3))
    g_ct = (mu_ct - O4) / h_ct
    k_mid = ((O7 - O1) - (O5 - O3)) / (2 * (O6 - O2))
    k_rect = ((O7 - O1) + (O6 - O2) - (O5 - O3)) / ((O7 - O1) + (O6 - O2) + (O5 - O3))
    k_ct = (3 * (O7 - O1) - 3 * (O6 - O2) + (O5 - O3)) / (3 * (O7 - O1) - 2 * (O6 - O2) + 3 * (O5 - O3))
    cl = 4 * O1 - 6 * O2 + 4 * O3 - O4; cr = -O4 + 4 * O5 - 6 * O6 + 4 * O7
    return dict(h_mid=h_mid, h_rect=h_rect, h_ct=h_ct, g_mid=g_mid, g_rect=g_rect, g_ct=g_ct,
                k_mid=k_mid, k_rect=k_rect, k_ct=k_ct, cl=cl, cr=cr)


def main():
    data, out = parse_args(__doc__)
    R = load_returns(data)[FUNDS].dropna() * 100
    rows = []
    for f in FUNDS:
        r = R[f].values; M = np.median(r); H = np.mean(np.abs(r - M))
        s = np.sort(r); n = len(s); lo, hi = s[: n // 2], s[n // 2:]
        K = (np.mean(np.abs(lo - np.median(lo))) + np.mean(np.abs(hi - np.median(hi)))) / (2 * H)
        G = (r.mean() - M) / H
        O = np.quantile(r, [i / 8 for i in range(1, 8)])
        q = rules(O)
        rows.append(dict(ticker=f, H=H, G=G, K=K,
                         h_mid_err=100 * (q['h_mid'] / H - 1), h_rect_err=100 * (q['h_rect'] / H - 1), h_ct_err=100 * (q['h_ct'] / H - 1),
                         g_mid=q['g_mid'], g_rect=q['g_rect'], g_ct=q['g_ct'], k_mid=q['k_mid'], k_rect=q['k_rect'], k_ct=q['k_ct'],
                         below_cl=np.mean(r < q['cl']), above_cr=np.mean(r > q['cr']),
                         beyond_3H=np.mean(np.abs(r - M) >= 3 * H)))
    t = pd.DataFrame(rows); t.round(5).to_csv(out / 'octiles.csv', index=False)
    print(t.round(3).to_string(index=False))
    with open(out / 'table_octiles.tex', 'w') as fh:
        for _, x in t.iterrows():
            fh.write(f"{x.ticker} & {latex_num(x.H, 3)} & {latex_num(x.h_mid_err, 0)} & {latex_num(x.h_rect_err, 0)} & {latex_num(x.h_ct_err, 0)} & "
                     f"{latex_num(x.G, 3)} & {latex_num(x.g_mid, 3)} & {latex_num(x.g_ct, 3)} & "
                     f"{latex_num(x.K, 3)} & {latex_num(x.k_mid, 3)} & {latex_num(x.k_ct, 3)} & "
                     f"{latex_num(100 * (x.below_cl + x.above_cr), 1)} & {latex_num(100 * x.beyond_3H, 1)}\\\\\n")
    print(open(out / 'table_octiles.tex').read())
    # reference laws (unit scale)
    for name, law, H in (('Gaussian', stats.norm, np.sqrt(2 / np.pi)), ('Laplace', stats.laplace, 1.0)):
        O = law.ppf([i / 8 for i in range(1, 8)]); q = rules(O)
        print(f"{name}: H errors mid {100 * (q['h_mid'] / H - 1):.1f}%, rect {100 * (q['h_rect'] / H - 1):.1f}%, "
              f"C-Trap {100 * (q['h_ct'] / H - 1):.1f}%; K mid {q['k_mid']:.3f}, C-Trap {q['k_ct']:.3f}; "
              f"mass outside cubic end points {100 * (law.cdf(q['cl']) + law.sf(q['cr'])):.1f}%; "
              f"P(|X-M|>=3H) {100 * 2 * law.sf(3 * H):.1f}%")


if __name__ == '__main__':
    main()
