"""Plot the CUSUM process and estimated change-point."""
import argparse, json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plots.typography import configure_typography
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results')
    args = p.parse_args()
    o = args.out
    r = json.loads((o / 'summary.json').read_text())
    c = pd.read_csv(o / 'cusum.csv', parse_dates=['date'])
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False})
    configure_typography(8)
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(c.date, c.max_abs, color='#194f78', lw=1.15, label='CUSUM process')
    ax.axhline(r['critical'], color='0.4', ls='--', lw=1, label='95% critical value')
    if r['reject']:
        cp = pd.Timestamp(r['first_after'])
        ax.axvline(cp, color='black', ls=':', lw=1, label='Estimated change-point')
        ax.scatter(cp, r['T'], color='#194f78', s=15, zorder=3)
        ax.annotate(cp.strftime('%d %b %Y'), (cp, r['T']), xytext=(9, -4), textcoords='offset points', ha='left', va='top', fontsize=9.5 * 8 / 7.25)
    ax.set(xlabel='Date', ylabel='CUSUM statistic')
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax.set_ylim(0, max(c.max_abs.max(), r['critical']) * 1.16)
    ax.legend(frameon=False, loc='upper right')
    fig.tight_layout()
    fig.savefig(o / 'cusum.pdf', bbox_inches='tight')
    fig.savefig(o / 'cusum.png', dpi=600, bbox_inches='tight')
    plt.close(fig)
if __name__ == '__main__':
    main()
