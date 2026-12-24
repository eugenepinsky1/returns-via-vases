"""Shared data loading, statistics and plotting style for the Returns via Vases scripts.

Every script takes --data (the folder written by download_spy_sector_etfs.py, holding
log_returns.csv and adj_close.csv) and --out (where tables, figures and LaTeX tables go).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# Colours used in every figure: SPY and Financials highlighted, the other funds grey.
FOC = {'SPY': '#1a1a1a', 'XLF': '#c8551b'}
GREY = '#b0b0b0'
BLUE = '#4a7ab5'
ORG = '#c8551b'


def parse_args(description):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--data', default=str(HERE.parent / 'data' / 'etf_data'),
                    help='folder with log_returns.csv and adj_close.csv (default: data/etf_data)')
    ap.add_argument('--out', default=str(HERE.parent / 'output'),
                    help='folder for result tables, figures and LaTeX tables (default: output)')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    return Path(a.data), out


def load_returns(data):
    """Daily log returns of adjusted closes, one column per fund, common dates only."""
    return pd.read_csv(Path(data) / 'log_returns.csv', index_col=0, parse_dates=True)


def load_prices(data):
    """Adjusted closes, one column per fund, common dates only."""
    return pd.read_csv(Path(data) / 'adj_close.csv', index_col=0, parse_dates=True)


def trapezoid(y, x):
    """np.trapezoid (NumPy 2) or np.trapz (NumPy 1)."""
    f = getattr(np, 'trapezoid', None) or np.trapz
    return f(y, x)


def gini(x):
    """Gini coefficient of a nonnegative sample."""
    s = np.sort(x)
    m = len(s)
    i = np.arange(1, m + 1)
    return 2 * np.sum(i * s) / (m * s.sum()) - (m + 1) / m


def topshare(x, q):
    """Share of the total held by the largest fraction q of the values."""
    s = np.sort(x)[::-1]
    k = int(round(q * len(s)))
    return s[:k].sum() / s.sum()


def hill(x, k):
    """Hill estimator of the tail index from the k largest values of x."""
    s = np.sort(x)[::-1]
    return 1 / np.mean(np.log(s[:k] / s[k]))


def lmom_ratios(x):
    """L-CV, L-skewness tau3 and L-kurtosis tau4 (Hosking's unbiased sample estimators)."""
    x = np.sort(x)
    m = len(x)
    i = np.arange(m)
    b0 = x.mean()
    b1 = np.sum(i * x) / (m * (m - 1))
    b2 = np.sum(i * (i - 1) * x) / (m * (m - 1) * (m - 2))
    b3 = np.sum(i * (i - 1) * (i - 2) * x) / (m * (m - 1) * (m - 2) * (m - 3))
    l1 = b0
    l2 = 2 * b1 - b0
    l3 = 6 * b2 - 6 * b1 + b0
    l4 = 20 * b3 - 30 * b2 + 12 * b1 - b0
    return l2 / l1, l3 / l2, l4 / l2


def drawdown_episodes(p):
    """Drawdown episodes of a price series: from a high to the next new high (or the end).

    Returns a list of dicts with integer positions start (the high), trough, end (the
    recovery, None if not recovered), depth (largest fall from the high) and dur_down.
    """
    p = np.asarray(p)
    peak = np.maximum.accumulate(p)
    dd = 1 - p / peak
    eps = []
    i = 0
    N = len(p)
    while i < N:
        if dd[i] > 0:
            j = i
            while j < N and dd[j] > 0:
                j += 1
            seg = dd[i:j]
            k = i + int(np.argmax(seg))
            eps.append(dict(start=i - 1, trough=k, end=j if j < N else None, depth=seg.max(),
                            dur_down=k - (i - 1), recovered=j < N))
            i = j
        else:
            i += 1
    return eps


def all_drawdowns(adj):
    """Drawdown episodes of every fund, as one table."""
    rows = []
    for t in adj.columns:
        for e in drawdown_episodes(adj[t].values):
            e.update(ticker=t, start_date=adj.index[e['start']].date(),
                     trough_date=adj.index[e['trough']].date())
            rows.append(e)
    return pd.DataFrame(rows)


def latex_num(x, d=2):
    """A number for a LaTeX table cell, in math mode, with a true minus sign."""
    return f"${x:.{d}f}$" if x >= 0 else f"$-{abs(x):.{d}f}$"


# ---------------------------------------------------------------- plotting style
def set_style():
    """Matplotlib settings used for the paper's figures (7.2 in wide, text 9/8/7 pt)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'axes.titleweight': 'normal',
        'axes.titlelocation': 'left', 'legend.fontsize': 8, 'xtick.labelsize': 7,
        'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False,
        'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42,
    })
    return plt


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    """Bold panel letter outside the top-left corner of the axes."""
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=10, fontweight='bold',
            va='bottom', ha='left')
