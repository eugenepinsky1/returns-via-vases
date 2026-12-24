# Returns via Vases

Code, result tables and figures for

> E. Pinsky, *Returns via Vases: Variance, Tails and Crises in the S&P 500 and Its Sectors*. Manuscript in preparation for the *Journal of Risk and Financial Management*.

The paper reads a record of daily returns as a vessel: each horizontal slice is a trading day, and its cross-sectional area is that day's squared return. The vessel's capacity is realized variance, and its Lorenz curve shows how much of the variance came from the most volatile days. The paper draws these vessels for SPY and the nine original Select Sector SPDR funds (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY) over 7043 common trading days, from 23 December 1998 to 23 December 2026. It studies the concentration of variance, tail indices, volatility clustering, the kylix shape of returns (an exponential bulk under a Pareto rim), drawdowns, differences between sectors, six market crises and three bubbles.

## Repository layout

```
code/      download script, analysis scripts s01–s09, common.py, run_all.py
results/   result tables (CSV) and the paper's LaTeX tables (.tex)
figures/   the paper's data figures (PNG)
data/      checksums and summary of the price files used; the prices themselves are not included
```

## Reproducing the results

Requires Python 3.9 or later.

```
pip install -r requirements.txt
python code/download_spy_sector_etfs.py      # daily prices from Yahoo Finance into data/etf_data
python code/run_all.py                       # every analysis, into output/ (about 20 s)
```

Each script can also run on its own; all take `--data` (default `data/etf_data`) and `--out` (default `output`). Two scripts read tables written by earlier ones: `s04` needs the outputs of `s02` and `s03`, and `s07` needs those of `s02` and `s05`.

Run on the price files used for the paper, the scripts reproduce every table in `results/` exactly. A fresh download will differ slightly where Yahoo Finance has revised its adjusted closes or added days since; see [`data/README.md`](data/README.md) for how to check whether your files match.

| Script | Paper | Writes |
|---|---|---|
| `s01_sample_statistics.py` | Table 1 | `sample_statistics.csv`, `table1_stats.tex` |
| `s02_variance_vessels.py` | Section 4.1, Figure 2, Table 2 (Gini and top shares) | `lorenz_variance.csv`, `fig_variance_vessels.png` |
| `s03_tail_index.py` | Section 4.2, Figure 3, Table 2 (tail index) | `hill_tail_index.csv`, `running_kurtosis.csv`, `fig_tails_kurtosis.png` |
| `s04_clustering.py` | Section 6, Figure 7, Table 2 | `clustering_ratio.csv`, `fig_clustering.png`, `table2_shape.tex` |
| `s05_kylix.py` | Sections 4.3 and 5, Figure 6, Table 3 | `kylix_fit.csv`, `fig_kylix.png`, `table3_kylix.tex` |
| `s06_drawdowns.py` | Section 7, Figure 9 | `drawdown_episodes.csv`, `drawdown_hazard.csv`, `fig_drawdowns.png` |
| `s07_sectors.py` | Section 8, Figure 10 | `lorenz_distance.csv`, `sector_correlation.csv`, `fig_sectors.png` |
| `s08_crises.py` | Section 9, Figure 11, Table 4 | `event_windows.csv`, `rolling_gini.csv`, `fig_events.png`, `table4_events.tex` |
| `s09_bubbles.py` | Section 10, Figure 14, Table 5 | `bubble_fits.csv`, `fig_bubbles.png`, `table5_bubbles.tex` |

`common.py` holds the shared pieces: data loading, the Gini coefficient, top shares, the Hill estimator, L-moments, drawdown episodes and the plotting style. The paper's other figures (1, 4, 5, 8, 12, 13 and 15) are reproduced from E. Pinsky, *The Vase as an Income Distribution*, and are not made here.

The figures in `figures/` are those in the paper. The scripts draw the same figures with plain matplotlib settings, so small details of styling can differ. Text labels in Figures 2, 3, 10 and 11 are placed by hand for this data and may need moving if the data change.

## Choices fixed in the code

- Returns are daily log returns of adjusted closes (total returns) on the common calendar of the ten funds; they are not demeaned.
- Hill estimator on |r|, zero returns dropped, at the largest 2.5%, 5% and 10% of days; standard error α/√k.
- Clustering windows of 21, 63 and 252 trading days; baseline of 1000 shuffles with seed 20261224.
- Kylix threshold chosen among the 50th to 99th percentiles of |r|, in steps of 0.5, by the Kolmogorov–Smirnov distance.
- A drawdown runs from a high to the next new high; its depth is the largest fall within it. Hazard bins are 1% wide up to 20% and 5% wide up to 60%.
- Crisis episodes are SPY drawdowns of 15% or more (`THRESHOLD` in `s08_crises.py`).
- Each run-up starts at the lowest close in the three years before the fund's peak. LPPLS bounds: 0.1 ≤ m ≤ 0.9, 6 ≤ ω ≤ 13, and t_c between the peak and 15% of the window length after it.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The result tables and figures are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The price data come from Yahoo Finance and are not redistributed here.

## Contact

Eugene Pinsky, Department of Computer Science, Metropolitan College, Boston University — epinsky@bu.edu
