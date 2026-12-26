"""Run every analysis of Returns via Vases in order.

Usage (from the repository root):  python code/run_all.py [--data data/etf_data] [--out output]
Later scripts read tables written by earlier ones (s04 reads s02 and s03; s07 reads s02 and s05).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ['s01_sample_statistics.py', 's02_variance_vessels.py', 's03_tail_index.py', 's04_clustering.py',
           's05_kylix.py', 's06_drawdowns.py', 's07_sectors.py', 's08_crises.py', 's09_bubbles.py',
           's10_volume_and_shadow.py', 's11_horizons.py', 's12_split_2018.py',
           's13_median_axis.py', 's14_bootstrap.py', 's15_lmoments.py', 's16_schematics.py', 's17_reading.py',
           's18_geometry.py', 's19_pappus.py', 's20_pools.py', 's21_toy.py', 's22_octiles.py', 's23_night_day.py', 's24_persistence.py', 's25_signed.py']

if __name__ == '__main__':
    for s in SCRIPTS:
        print(f'\n===== {s}', flush=True)
        subprocess.run([sys.executable, str(HERE / s), *sys.argv[1:]], check=True)
