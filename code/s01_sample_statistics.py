"""Table 1: descriptive statistics of daily log returns for SPY and the nine sector funds.

Writes sample_statistics.csv and table1_stats.tex.
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))  # find common.py beside this script

from common import parse_args, load_returns, latex_num

NAMES = {'SPY': 'S&P 500', 'XLB': 'Materials', 'XLE': 'Energy', 'XLF': 'Financials',
         'XLI': 'Industrials', 'XLK': 'Technology', 'XLP': 'Consumer Staples',
         'XLV': 'Health Care', 'XLU': 'Utilities', 'XLY': 'Consumer Discretionary'}


def main():
    data, out = parse_args(__doc__)
    lr = load_returns(data)
    rows = []
    for t in lr.columns:
        r = lr[t]
        rows.append({'ticker': t, 'sector': NAMES[t], 'n': len(r),
                     'ann_mean_pct': 252 * r.mean() * 100, 'ann_vol_pct': np.sqrt(252) * r.std() * 100,
                     'skew': r.skew(), 'excess_kurtosis': r.kurt(),
                     'min_pct': r.min() * 100, 'min_date': r.idxmin().date(),
                     'max_pct': r.max() * 100, 'max_date': r.idxmax().date()})
    st = pd.DataFrame(rows)
    st.to_csv(out / 'sample_statistics.csv', index=False, float_format='%.4f')
    print(st.round(2).to_string(index=False))

    f = latex_num
    lines = [r"\begin{table}[H]",
             r"\caption{Daily log returns of SPY and the nine sector funds, 23 December 1998 to 23 December 2026 ($n=7043$ days each). Mean and volatility are annualized with 252 days; kurtosis is excess kurtosis. Worst and best days are daily log returns (in per cent) with their dates. Consumer Discr.: Consumer Discretionary.\label{tab:stats}}",
             r"\begin{adjustwidth}{-\extralength}{0cm}",
             r"\begin{tabularx}{\fulllength}{llCCCCcc}",
             r"\toprule",
             r"\textbf{Fund} & \textbf{Sector} & \textbf{Mean (\%)} & \textbf{Vol. (\%)} & \textbf{Skew.} & \textbf{Kurt.} & \textbf{Worst day} & \textbf{Best day}\\",
             r"\midrule"]
    for _, r in st.iterrows():
        sec = r['sector'].replace('&', '\\&').replace('Discretionary', 'Discr.')
        lines.append(f"{r['ticker']} & {sec} & {f(r['ann_mean_pct'])} & {f(r['ann_vol_pct'])} & {f(r['skew'])} & {f(r['excess_kurtosis'])} & {f(r['min_pct'])} ({r['min_date']}) & {f(r['max_pct'])} ({r['max_date']})\\\\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{adjustwidth}", r"\end{table}"]
    (out / 'table1_stats.tex').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
