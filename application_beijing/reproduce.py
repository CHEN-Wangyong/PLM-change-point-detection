"""Reproduce the Beijing air quality application and both manuscript figures."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=2)
    parser.add_argument('--out', type=Path, default=ROOT / 'results')
    parser.add_argument('--prepared', action='store_true', help='Use the supplied daily data.')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    out = args.out.resolve()
    if args.prepared:
        source = ['--data', str(ROOT / 'data/model_data.csv')]
    else:
        source = ['--raw', str(ROOT / 'data/beijing_air_quality.zip')]
    commands = [
        ['run_analysis.py', *source, '--out', str(out), '--bootstrap', '2000', '--jobs', str(args.jobs)],
        ['plot_relationships.py', '--data', str(out / 'model_data.csv'), '--out', str(out)],
        ['plot_cusum.py', '--out', str(out)],
    ]
    for command in commands:
        subprocess.run([sys.executable, str(ROOT / command[0]), *command[1:]], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
