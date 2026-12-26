# Returns via Vases

Code, result tables and figures for

> E. Pinsky, *Returns via Vases: The Volume, Wall and Shape of Risk in the S&P 500 and Its Sectors*. Manuscript in preparation for the *Journal of Risk and Financial Management*.

The paper reads a record of daily returns as a vessel: each horizontal slice is a trading day, and its cross-sectional area is that day's squared return. The vessel's capacity is realized variance, and its Lorenz curve shows how much of the variance came from the most volatile days. The paper draws these vessels for SPY and the nine original Select Sector SPDR funds (XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY) over 7043 common trading days, from 23 December 1998 to 23 December 2026. It studies the concentration of variance, tail indices, variance against mean absolute deviation and the Pietra index, volatility clustering, the kylix shape of returns (an exponential bulk under a Pareto rim), drawdowns, differences between sectors, six market crises, three bubbles and longer horizons.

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
python code/run_all.py                       # every analysis, into output/ (about a minute)
```

Each script can also run on its own; all take `--data` (default `data/etf_data`) and `--out` (default `output`). Two scripts read tables written by earlier ones: `s04` needs the outputs of `s02` and `s03`, and `s07` needs those of `s02` and `s05`.

Run on the price files used for the paper, the scripts reproduce every table in `results/` exactly. A fresh download will differ slightly where Yahoo Finance has revised its adjusted closes or added days since; see [`data/README.md`](data/README.md) for how to check whether your files match.

| Script | Paper | Writes |
|---|---|---|
| `s01_sample_statistics.py` | Table 1 | `sample_statistics.csv`, `table1_stats.tex` |
| `s02_variance_vessels.py` | Section 4.1, Figure 3, Table 2 (Gini and top shares) | `lorenz_variance.csv`, `fig_variance_vessels.png` |
| `s03_tail_index.py` | Section 4.3, Figure 5, Table 2 (tail index) | `hill_tail_index.csv`, `running_kurtosis.csv`, `fig_tails_kurtosis.png` |
| `s04_clustering.py` | Section 7, Figure 21, Table 2 | `clustering_ratio.csv`, `fig_clustering.png`, `table2_shape.tex` |
| `s05_kylix.py` | Sections 4.4 and 6, Figure 19, Table 10 | `kylix_fit.csv`, `fig_kylix.png`, `table4_kylix.tex` |
| `s06_drawdowns.py` | Section 8.2, Figure 25 | `drawdown_episodes.csv`, `drawdown_hazard.csv`, `fig_drawdowns.png` |
| `s07_sectors.py` | Section 10, Figures 29 and 30 | `lorenz_distance.csv`, `sector_correlation.csv`, `fig_sectors.png`, `fig_sectors_shape.png` |
| `s08_crises.py` | Section 11, Figure 31, Table 13 | `event_windows.csv`, `rolling_gini.csv`, `fig_events.png`, `table5_events.tex` |
| `s09_bubbles.py` | Section 12, Figure 34, Table 14 | `bubble_fits.csv`, `fig_bubbles.png`, `table6_bubbles.tex` |
| `s10_volume_and_shadow.py` | Section 5, Figure 9, Table 4; correlation check of Section 10 | `volume_and_shadow.csv`, `fig_shadow.png` |
| `s11_horizons.py` | Section 13, Figure 35, Table 15 | `horizons.csv`, `fig_horizons.png` |
| `s12_split_2018.py` | Appendix Table A2 | `split_2018.csv` |
| `s13_median_axis.py` | Section 5.4 and Remarks 3 and 4 (median axis, mean or median axis, MAD skewness and kurtosis, the waist) | `median_axis.csv`, `median_axis_stability.csv`, `median_axis_benchmarks.csv` |
| `s14_bootstrap.py` | Appendix C, Table A3, and the intervals quoted in Sections 4, 5.1, 5.4 and 10 | `bootstrap_intervals.csv`, `bootstrap_contrasts.csv` |
| `s15_lmoments.py` | Sections 5.5 and 5.6, Figure 17, Appendix Table A4 | `lmoments_full.csv`, `lmoments_bootstrap.csv`, `lmoments_standardized.csv`, `annual_shape.csv`, `fig_annual_shape.png` |
| `s16_schematics.py` | Sections 6 and 8.2, Figures 18 and 24 (schematic vessels with Met Open Access photographs in `figures/photos/`) | `fig_exponential_vessel.png`, `fig_hazard_ladder.png` |
| `s17_reading.py` | Section 4.1, Figure 1 (the vessel reading for returns, with Met Open Access photographs) | `fig_intro_cylinders.png` |
| `s18_geometry.py` | Section 5.2, Propositions 3 and 4, Figure 12, Tables 5–7 (Pappus's theorems, centroids, two-level record, radius of gyration, the four axes) | `geometry.csv`, `table_geometry.tex`, `fig_geometry.png` |
| `s19_pappus.py` | Section 5.1, Figure 7 (Pappus's two theorems on a cone; no data) | `fig_pappus.png` |
| `s20_pools.py` | Section 8.1, Proposition 10, Figure 23, Table 11 (drawdowns as pools, bounds on the maximum drawdown, 1000 random orders) | `pools.csv`, `table_pools.tex`, `fig_pools.png` |
| `s21_toy.py` | Examples 1–13 and their small figures, Figures 2, 8, 10, 11, 13–16, 20, 22, 26 and 27 (the ten-day record worked by hand; no data; random orders enumerated over all 10! orders) | `toy_numbers.csv`, `fig_toy01_vessel.png` … `fig_toy12_night_day_vessels.png` |
| `s22_octiles.py` | Section 5.4, Remark 5 and Table 8 (H, G and K from octiles by the midpoint, rectangle and C-Trapezoid rules of Kundu, Kaur and Pinsky 2026; the Markov bound) | `octiles.csv`, `table_octiles.tex` |
| `s23_night_day.py` | Section 9, Proposition 11, Figure 28, Table 12 (each day split into night, previous close to open, and day, open to close; reads `raw/<TICKER>.csv`) | `night_day.csv`, `table_night_day.tex`, `fig_night_day.png`, `night_day_noise.csv` (bounds on opening noise) |
| `s24_persistence.py` | Section 5.6, last paragraph and Table 9, and the conclusions (does a year's shape persist, and does it add to volatility in predicting next year's worst day, maximum drawdown and volatility; 2000 resamples of whole years) | `persistence.csv`, `persistence_pairs.csv`, `table_persistence.tex` |
| `s25_signed.py` | Section 4.2, Figure 4, Table 3 (each day colored by the sign of its return and the vessel split at zero into an up and a down vessel: shares of days, realized semivariances, mean moves, Gini coefficients within each) | `signed.csv`, `table_signed.tex`, `fig_signed.png` |

`common.py` holds the shared pieces: data loading, the Gini coefficient, top shares, the Hill estimator, L-moments, drawdown episodes and the plotting style. The paper's other figures (1, 4, 6, 9, 13, 14 and 17) are reproduced from E. Pinsky, *The Vase as an Income Distribution*, and are not made here.

The figures in `figures/` are those in the paper. Four of them are reproduced from Pinsky's vase paper and are not drawn by any script here: `fig_zipf.png` (Figure 6, horns of finite and infinite capacity), `fig1_spiral_pareto.png` (Figure 32, growth stopped at a random time), `fig5_discrete_scale.png` (Figure 33, discrete self-similarity; its panel (c) is reproduced from Shah (2025), CC BY 4.0) and `fig_selfsimilar_pareto.png` (Figure 36, self-similar subdivision). They are included so that `figures/` holds every figure of the paper. Scripts s01–s09 draw the same figures with plain matplotlib settings, so small details of styling can differ; s07, s10, s11, s15, s16, s17, s18, s19, s20, s21, s23 and s25 draw exactly the paper's Figures 1, 2, 4, 7–18, 20, 22–24, 26–30 and 35. Tables 4, 15 and A2 are written as CSV files; `s10` prints the LaTeX rows of Table 4, `s18` those of Table 6, `s20` those of Table 11, `s22` those of Table 8 and `s23` those of Table 12 and `s25` those of Table 3; `s24` writes Table 9 whole. Text labels in Figures 3, 5, 30 and 31 are placed by hand for this data and may need moving if the data change.

## Choices fixed in the code

- Returns are daily log returns of adjusted closes (total returns) on the common calendar of the ten funds; they are not demeaned.
- Hill estimator on |r|, zero returns dropped, at the largest 2.5%, 5% and 10% of days; standard error α/√k.
- Clustering windows of 21, 63 and 252 trading days; baseline of 1000 shuffles with seed 20261224.
- Kylix threshold chosen among the 50th to 99th percentiles of |r|, in steps of 0.5, by the Kolmogorov–Smirnov distance.
- A drawdown runs from a high to the next new high; its depth is the largest fall within it. Hazard bins are 1% wide up to 20% and 5% wide up to 60%.
- Crisis episodes are SPY drawdowns of 15% or more (`THRESHOLD` in `s08_crises.py`).
- Section 5 (`s10`) measures MAD about the mean of log returns; the Pietra index of gross returns uses simple returns. Its correlation check sorts days by SPY's same-day move and by SPY's volatility over the 21 days before, with a block bootstrap of 2000 resamples of 21-day blocks (seed 0).
- Section 5.2 (`s18`) uses deviations from the mean; the 5% expected shortfall is the mean of the days at or below the 5% quantile, and the expectile is found by root-finding.
- Section 8.1 (`s20`) uses the log price, the running sum of daily log returns, and log drawdowns; the random orders are 1000 permutations of each fund's returns (seed 0).
- Section 5.4 (`s13`) measures deviations from the median of log returns; the sub-periods are 1998–2007, 1998–2012, 2013–2026 and the full sample; the Gaussian and Laplace benchmarks are computed from the laws, not simulated.
- Appendix C (`s14`) uses circular moving blocks of 21 trading days, the same blocks for all ten funds, 2000 resamples (seed 0) and percentile intervals; `s14` prints the LaTeX rows of Table A3.
- Sections 5.5–5.6 (`s15`) use unbiased probability-weighted moments for the L-moments, calendar years with at least 200 trading days, a within-year bootstrap (300 resamples, seed 1) for the standard error of a year's L-kurtosis, and the block bootstrap of `s14` for Table A4, whose LaTeX rows it prints.
- The photographs in `figures/photos/` are public-domain images from The Metropolitan Museum of Art's Open Access collection (objects 01.4.86, 12.187.5, 1979.446 and 29.131.6).
- Section 9 (`s23`) puts each open on the adjusted scale with that day's factor Adj Close / Close, so dividends fall in the night; night and day log returns add up to the close-to-close log return exactly. Days whose open equals the previous close are flagged as possibly stale.
- Section 13 (`s11`) and Table A2 (`s12`) use demeaned returns. At each horizon h, statistics are averaged over the h possible starting days of non-overlapping h-day returns; the benchmark is 500 shuffles of the daily returns (seed 0).
- Each run-up starts at the lowest close in the three years before the fund's peak. LPPLS bounds: 0.1 ≤ m ≤ 0.9, 6 ≤ ω ≤ 13, and t_c between the peak and 15% of the window length after it.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The result tables and figures are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The price data come from Yahoo Finance and are not redistributed here.

## Contact

Eugene Pinsky, Department of Computer Science, Metropolitan College, Boston University — epinsky@bu.edu
