#!/usr/bin/env python3
"""Quick dependency and source-integrity check, without running Monte Carlo."""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
SOURCE_SHA={
    'dgp_semiparametric.py':'6fa352780b5d553e95f1cdba07b97ffecaa72af761862e4f16fffc3e6d9fd6a5',
    'semiparametric_runner.py':'36682dbfefaf4ec1f9e81b0208a6ae108ae3f91d6bc37462fc00dc80cec02f79',
    'score_core.py':'4805c54d8e581dc1aae5fdfd9ff06e5c290e239ab1f90d27516a51193f292a42'
}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--core-dir',default=None,help='Directory containing score_core.py')
    a=ap.parse_args()
    print('Python:',sys.version.split()[0]);print('Project:',ROOT)
    for pkg in ('numpy','pandas','scipy','sklearn','joblib'):
        spec=importlib.util.find_spec(pkg)
        print(pkg, 'OK' if spec is not None else 'MISSING')
        if spec is None:raise SystemExit('Install the missing Python packages before running')
    for name,sha in SOURCE_SHA.items():
        got=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
        print(name,'OK' if got==sha else 'CHECKSUM MISMATCH')
        if got!=sha:raise SystemExit('Source checksum mismatch: '+name)
    core=ROOT/'score_core.py'
    if a.core_dir:core=Path(a.core_dir).expanduser().resolve()/'score_core.py'
    print('Core module:', str(core) if core.is_file() else 'NOT FOUND')
    if core.is_file():
        from proposed_adapter import load_core_and_runner
        load_core_and_runner(a.core_dir)
        print('Proposed dependency import PASSED')
    else:
        raise SystemExit('Core module not found')
    print('Environment and source checks passed.')

if __name__=='__main__':main()
