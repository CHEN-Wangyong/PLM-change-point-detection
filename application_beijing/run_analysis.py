"""Test and locate regression coefficient changes in the Beijing data."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import argparse, json
import numpy as np, pandas as pd
from data import prepare
from spline_solver import core, affine_certified, spline_basis, make
COLS = ['SO2', 'NO2', 'CO', 'O3', 'PRES', 'DEWP', 'WSPM', 'RAIN']

def solve_grid(args):
    P, W, tr, va, blocks, r, grid = args
    n, K = P.shape
    solver = None
    out = []
    records = []
    for eta in grid:
        cs = []
        nc = 0
        for j in range(W.shape[1]):
            try:
                _, co, cert = affine_certified(P, W[:, j:j + 1], tr, eta)
                c = co[:, :, 0]
                how = 'affine KKT'
            except RuntimeError:
                if solver is None:
                    solver = make(P, tr)
                init = affine_certified(P, W[:, j:j + 1], tr, 153.6)[1][:, :, 0]
                c = solver(W[:, j], eta, init)
                how = 'QP'
                nc += 1
            cs.append(c)
            records.append(dict(fold=r, eta=float(eta), column=j, solver=how))
        coef = np.stack(cs, axis=2)
        if r >= 0:
            coef = core.complete_coeff(coef, blocks, r, 5, tr)
        pred = np.einsum('tk,tkm->tm', P, coef)
        loss = float(np.max(np.mean((W[va] - pred[va]) ** 2, axis=0))) if len(va) else None
        out.append((pred, coef, loss))
        print('fold', r, 'eta', eta, 'loss', loss, 'QP columns', nc, flush=True)
    return (out, records)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--raw', type=Path)
    parser.add_argument('--data', type=Path, default=Path(__file__).parent / 'data/model_data.csv')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'results')
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = prepare(args.raw) if args.raw else pd.read_csv(args.data, index_col=0, parse_dates=True)
    assert (df.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    n = len(df)
    p = len(COLS)
    W = df[['PM2.5'] + COLS].to_numpy()
    W = (W - W.mean(0)) / W.std(0)
    Y = W[:, 0]
    X = W[:, 1:]
    z = df.TEMP.to_numpy()
    P = spline_basis((z - z.min()) / (z.max() - z.min()))
    m = core.block_rule(n, p)
    blocks = core.make_blocks_exact(n, m)
    buf = max(1, n // (20 * len(blocks)))
    folds = core.folds_within_blocks_exact(blocks, 5, buf)
    grid = core.ETA_GRID
    tasks = [(P, W, tr, va, blocks, r, grid) for r, (tr, va) in enumerate(folds)]
    with ProcessPoolExecutor(max_workers=args.jobs) as ex:
        res = list(ex.map(solve_grid, tasks))
    losses = np.mean([[e[2] for e in rr[0]] for rr in res], axis=0)
    j = int(np.argmin(losses))
    eta = grid[j]
    muf = [rr[0][j][0] for rr in res]
    print('CV', losses, 'selected', eta, flush=True)
    full, rec = solve_grid((P, W, np.arange(n), np.array([], int), blocks, -1, [eta]))
    mu, coef, _ = full[0]
    beta, lam, bloss, Xr, Yr = core.lasso_cv_foldresid(X, Y, muf, folds, mu)
    O, od = core.omega_fixed(Xr, blocks, m)
    assert O is not None
    e = Yr - Xr @ beta
    score = np.einsum('tij,tj->ti', O, Xr) * e[:, None]
    T, crit, pv, kh = core.calc_stat_boot(score, B=args.bootstrap)
    ks = np.arange(max(2, int(np.ceil(0.15 * n))), min(n - 1, int(np.floor(0.85 * n))) + 1)
    sig = np.maximum(np.sqrt(np.mean(np.diff(score, axis=0) ** 2 / 2, axis=0)), 1e-10)
    Z = (np.cumsum(score, 0)[ks - 1] - ks[:, None] / n * score.sum(0)) / np.sqrt(n) / sig
    coord = COLS[np.argmax(abs(Z[ks == kh][0]))]
    result = dict(n=n, p=p, d=1, K=P.shape[1], B=args.bootstrap, eta=float(eta), lambda_beta=lam, **od, T=T, critical=crit, pvalue=pv, reject=bool(pv <= 0.05), khat=kh if pv <= 0.05 else None, last_before=str(df.index[kh - 1].date()) if pv <= 0.05 else None, first_after=str(df.index[kh].date()) if pv <= 0.05 else None, max_coordinate=coord if pv <= 0.05 else None)
    (args.out / 'summary.json').write_text(json.dumps(result, indent=2))
    print(result, flush=True)
    pd.DataFrame({'eta': grid, 'cv_loss': losses}).to_csv(args.out / 'mean_cv.csv', index=False)
    pd.DataFrame({'lambda': core.lasso_lambda_grid(n, p), 'cv_loss': bloss}).to_csv(args.out / 'lasso_cv.csv', index=False)
    pd.DataFrame([x for rr in res for x in rr[1]] + rec).to_csv(args.out / 'solver_status.csv', index=False)
    df.to_csv(args.out / 'model_data.csv')
    pd.DataFrame({'variable': COLS, 'pooled_beta': beta}).to_csv(args.out / 'pooled_coefficients.csv', index=False)
    c = pd.DataFrame(Z, columns=COLS)
    c.insert(0, 'date', df.index[ks])
    c.insert(0, 'k', ks)
    c['max_abs'] = np.max(abs(Z), axis=1)
    c.to_csv(args.out / 'cusum.csv', index=False)
if __name__ == '__main__':
    main()
