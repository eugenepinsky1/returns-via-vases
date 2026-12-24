"""Appendix Table A2: XLK, XLY and SPY before and after the September 2018 sector change.

Usage: python code/s12_split_2018.py [--data data/etf_data] [--out output]   (writes split_2018.csv)
"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script
from common import parse_args, load_prices
data, out = parse_args(__doc__)
R = np.log(load_prices(data)).diff().dropna(); rows = []
for t in ("SPY", "XLK", "XLY"):
    for nm, x in (("before", R[t][:"2018-09-30"].values), ("after", R[t]["2018-10-01":].values)):
        d = x - x.mean(); q = np.sort(d * d); n = len(q); k = round(.05 * n); s = np.sort(np.abs(x))[::-1]
        rows.append((t, nm, n, d.std() * 252**.5 * 100, (2 * np.arange(1, n + 1) - n - 1) @ q / n**2 / q.mean(), q[-round(.01 * n):].sum() / q.sum(),
                     np.abs(d).mean() / d.std(), 1 / np.log(s[:k] / s[k]).mean()))
t = pd.DataFrame(rows, columns=["ticker", "period", "n", "vol_ann_pct", "gini", "top1", "mad_over_sd", "hill5"])
t.round(4).to_csv(out / "split_2018.csv", index=False); print(t.round(3))
