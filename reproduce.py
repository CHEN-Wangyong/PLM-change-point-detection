#!/usr/bin/env python3
"""Regenerate manuscript summaries and figures from saved results.
"""
from pathlib import Path
import argparse
import itertools
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from plots.rejection import plot_rejection_grid
from plots.additional import plot_localization, plot_robustness
from plots.runtime import plot_runtime
from plots.linear import plot_linear

ROOT = Path(__file__).resolve().parent
NS = [150, 200, 300, 400]
PS = [50, 100, 200]
SC = ['S1', 'S2', 'S3']
CS = [0, 2, 3, 4, 5, 6, 7, 8]
ALT = CS[1:]
RHO = [0., .35, .60]


def read_files(files):
    files = sorted(files)
    if not files:
        raise FileNotFoundError('No input CSVs found')
    return pd.concat([pd.read_csv(p) for p in files], ignore_index=True)


def check_grid(d, keys, expected, reps, repeat):
    actual = d.groupby(keys, dropna=False).size().to_dict()
    expected = set(expected)
    if set(actual) != expected or any(v != reps for v in actual.values()):
        raise ValueError(f'Unexpected grid or replication counts: {keys}')
    if d.duplicated(keys + [repeat]).any():
        raise ValueError(f'Duplicate replication keys: {keys}')
    if repeat == 'rep_index' and not d.groupby(keys)[repeat].agg(lambda s: set(s) == set(range(reps))).all():
        raise ValueError(f'Unexpected replication indices: {keys}')


def summarize(d, keys):
    out = d.groupby(keys, as_index=False).agg(reps=('reject','size'), rejection=('reject','mean'), mean_abs_tau_error=('abs_tau_error','mean'))
    out['mcse'] = np.sqrt(out.rejection*(1-out.rejection)/out.reps)
    return out


def semiraw(root, grid):
    d = read_files((root/grid).rglob('*_raw.csv'))
    if not (d.failed.eq(0).all() and d.Bboot.eq(500).all() and d.R.eq(5).all()):
        raise ValueError(f'Unexpected failed fits or calibration settings: {grid}')
    if not d.reject.isin([0,1]).all():
        raise ValueError(f'Invalid rejection indicator: {grid}')
    if grid != 'runtime_study':
        if d.loc[d.C_delta.gt(0), ['khat','k0']].isna().any().any():
            raise ValueError('Missing alternative location estimate')
        # Mean absolute error over ALL alternative replications, not conditional on rejection.
        d['abs_tau_error'] = np.where(d.C_delta.gt(0), (d.khat-d.k0).abs()/d.n, np.nan)
    return d


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=ROOT/'archived_results')
    ap.add_argument('--out',type=Path,default=ROOT/'reproduced')
    ap.add_argument('--case-input', type=Path, default=ROOT/'archived_results'/'beijing')
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    a.out = a.out.resolve()
    if a.out == ROOT or any(a.out.is_relative_to(ROOT / name) for name in ('archived_results', 'reported_results', 'reference_figures')):
        ap.error('Select a separate output directory.')
    root=a.input/'semiparametric'
    raw=semiraw(root,'np_grid'); raw=raw[raw.C_delta.isin(CS)].copy()
    check_grid(raw,['n','p','scenario','C_delta'],itertools.product(NS,PS,SC,CS),500,'rep_index')
    assert raw.tau0.eq(.5).all()
    main=summarize(raw,['n','p','scenario','tau0','C_delta']); main.to_csv(a.out/'semiparametric_rejection.csv',index=False)
    loc=semiraw(root,'location_grid'); check_grid(loc,['scenario','tau0','C_delta'],itertools.product(SC,[.25,.75],ALT),500,'rep_index')
    assert loc.n.eq(200).all() and loc.p.eq(100).all()
    loc=summarize(loc,['n','p','scenario','tau0','C_delta']); mid=main.query('n == 200 and p == 100'); loc=pd.concat([loc,mid[mid.C_delta.gt(0)]],ignore_index=True)
    loc.to_csv(a.out/'location_by_tau.csv',index=False)
    main.query('p == 100 and C_delta > 0').to_csv(a.out/'location_by_n.csv',index=False)
    null=mid[mid.C_delta.eq(0)].copy(); table=pd.concat([loc]+[null.assign(tau0=t) for t in [.25,.5,.75]],ignore_index=True)
    table=table.pivot(index=['tau0','scenario'],columns='C_delta',values='rejection').reindex(columns=CS)
    table.to_csv(a.out/'location_rejection_table.csv',float_format='%.3f')
    plot_rejection_grid(main, a.out)
    plot_localization(main, loc, a.out)
    error=semiraw(root,'error_grid').rename(columns={'error_design':'error_family'}); check_grid(error,['error_family','C_delta'],itertools.product(['normal','t3','contaminated_normal'],CS),500,'rep_index')
    dep=semiraw(root,'dependence_grid'); check_grid(dep,['rho_x','C_delta'],itertools.product([0.,.6],CS),500,'rep_index')
    base=mid[mid.scenario.eq('S2')]
    es=pd.concat([summarize(error,['error_family','C_delta']),base.assign(error_family='t5')],ignore_index=True)
    ds=pd.concat([summarize(dep,['rho_x','C_delta']),base.assign(rho_x=.35)],ignore_index=True)
    es[['error_family','C_delta','reps','rejection','mcse']].to_csv(a.out/'error_rejection.csv',index=False)
    ds[['rho_x','C_delta','reps','rejection','mcse']].to_csv(a.out/'dependence_rejection.csv',index=False)
    plot_robustness(es, ds, a.out)
    # Paired linear comparisons: merge/check the same DGP id and seed across methods.
    comp=read_files([a.input/m/f'n{n}'/'results.csv' for m in ['horvath','liu'] for n in [200,300]])
    methods=['Proposed','JBES2024','Liu2026_BootstrapII']
    check_grid(comp,['method','n','rho_x','C_delta'],itertools.product(methods,[200,300],RHO,CS),500,'id')
    assert comp.status.eq('ok').all() and comp.p.eq(100).all() and comp.reject.isin([0,1]).all()
    assert comp.loc[comp.C_delta.gt(0),['k0','khat']].notna().all().all()
    paired=comp.groupby('id').agg(methods=('method','nunique'),seeds=('seed','nunique'),k0s=('k0','nunique'),rows=('method','size'))
    assert len(paired)==24000 and paired.methods.eq(3).all() and paired.seeds.eq(1).all() and paired.k0s.eq(1).all() and paired.rows.eq(3).all()
    comp['abs_tau_error']=np.where(comp.C_delta.gt(0),(comp.khat-comp.k0).abs()/comp.n,np.nan)
    cmp=summarize(comp,['method','n','p','rho_x','C_delta']);cmp.to_csv(a.out/'linear_comparison.csv',index=False)
    plot_linear(cmp, a.out)
    runtime=semiraw(root,'runtime_study');check_grid(runtime,['n','p'],itertools.product(NS,PS),30,'rep_index')
    assert runtime.scenario.eq('S2').all() and runtime.C_delta.eq(5).all()
    # Timing driver records full wall-clock time in runtime_sec.
    col='runtime_sec'
    if col not in runtime: raise ValueError(f'Expected {col}; got {runtime.columns.tolist()}')
    rt=runtime.groupby(['n','p'],as_index=False).agg(reps=(col,'size'),mean_runtime_sec=(col,'mean'),sd_runtime_sec=(col,'std'));rt.to_csv(a.out/'runtime_summary.csv',index=False)
    plot_runtime(rt.assign(failures=0), a.out)
    print(f'Main simulation rows: {len(raw):,}')
    print(f'Linear comparison rows: {len(comp):,}; runtime rows: {len(runtime):,}')
    case_out = a.out / 'beijing'
    case_out.mkdir(exist_ok=True)
    for f in sorted(a.case_input.iterdir()):
        if f.suffix in ('.csv', '.json'):
            target = case_out / f.name
            if f.resolve() != target.resolve():
                shutil.copy2(f, target)
    scripts = ROOT / 'application_beijing'
    subprocess.run([sys.executable, str(scripts/'plot_relationships.py'), '--data', str(case_out/'model_data.csv'), '--out', str(case_out)], check=True)
    subprocess.run([sys.executable, str(scripts/'plot_cusum.py'), '--out', str(case_out)], check=True)
    for suffix in ('pdf', 'png'):
        shutil.copy2(case_out/f'partial_relationships.{suffix}', a.out/f'beijing_relationships.{suffix}')
        shutil.copy2(case_out/f'cusum.{suffix}', a.out/f'beijing_cusum.{suffix}')
    print(f'Saved summaries and figures to {a.out}')

if __name__=='__main__': main()
