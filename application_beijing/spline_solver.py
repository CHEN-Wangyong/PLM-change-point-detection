"""Convex optimization of the penalized spline coefficient paths."""
import time
import numpy as np
import casadi as ca
from scipy import sparse
from sklearn.linear_model import Lasso
from sklearn.preprocessing import SplineTransformer
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "semiparametric" / "src"))
import score_core as core

def spline_basis(z: np.ndarray) -> np.ndarray:
    """Fixed cubic B-spline basis on [0,1] with six columns."""
    z = np.asarray(z, float).reshape(-1, 1)
    knots = np.array([[0.0], [1.0 / 3.0], [2.0 / 3.0], [1.0]])
    tr = SplineTransformer(degree=3, knots=knots, include_bias=True, extrapolation='constant')
    return tr.fit_transform(z)

def affine_certified(P, W, tr, eta, tol=1e-07):
    """Exact-objective candidate G_t=a+u_t b, certified by KKT to tolerance.
    Scaled objective: 0.5||P G-W||^2+eta||D1 G||_1+n eta||D2 G||_1.
    D1 dual is constant over time; D2 dual is reconstructed from stationarity.
    """
    n, K = P.shape
    u = np.arange(n) / (n - 1)
    A = P[tr]
    B = (P * u[:, None])[tr]
    y = W[tr]
    ap = np.linalg.pinv(A)
    B0 = B - A @ (ap @ B)
    y0 = y - A @ (ap @ y)
    slope = np.column_stack([Lasso(alpha=eta / len(tr), fit_intercept=False, max_iter=100000, tol=1e-11).fit(B0, y0[:, j]).coef_ for j in range(y.shape[1])])
    intercept = ap @ (y - B @ slope)
    G = intercept[None, :, :] + u[:, None, None] * slope[None, :, :]
    pred = np.einsum('tk,tkm->tm', P, G)
    grad = np.zeros_like(G)
    grad[tr] = P[tr, :, None] * (pred - W)[tr, None, :]
    d1 = -np.einsum('t,tkm->km', u, grad)
    res = grad.copy()
    res[0] -= d1
    res[-1] += d1
    d2 = -np.cumsum(np.cumsum(res, axis=0), axis=0)[:-2]
    stat = res.copy()
    stat[:-2] += d2
    stat[1:-1] -= 2 * d2
    stat[2:] += d2
    active = np.abs(slope) > 1e-09
    cert = {'dual1_ratio': float(np.max(np.abs(d1)) / eta), 'dual2_ratio': float(np.max(np.abs(d2)) / (eta * n)), 'stationarity_max': float(np.max(np.abs(stat))), 'active_sign_error': float(np.max(np.abs(d1[active] / eta - np.sign(slope[active])))) if active.any() else 0.0, 'second_difference_max': float(np.max(np.abs(np.diff(G, n=2, axis=0))))}
    if max(cert['dual1_ratio'], cert['dual2_ratio']) > 1 + tol or max(cert['stationarity_max'], cert['active_sign_error'], cert['second_difference_max']) > tol:
        raise RuntimeError(f'Affine KKT check failed at eta={eta}: {cert}')
    return (pred, G, cert)

def make(P, tr):
    n, K = P.shape
    N = n * K
    base = core.CachedMaskedTrend(P, tr)
    A = base.P[tr]
    D = sparse.vstack([base.D1, n * base.D2], format='csc')
    M = D.shape[0]
    I = sparse.eye(M, format='csc')
    E = sparse.vstack([sparse.hstack([D, -I]), sparse.hstack([-D, -I])], format='csc')
    H = sparse.block_diag([A.T @ A, sparse.csc_matrix((M, M))], format='csc')
    opts = {'print_time': False, 'error_on_fail': False, 'ipopt.print_level': 0, 'ipopt.sb': 'yes', 'ipopt.tol': 1e-07, 'ipopt.max_iter': 200, 'ipopt.linear_solver': 'mumps'}
    x = ca.MX.sym('x', N + M)
    h = ca.DM(H)
    e = ca.DM(E)
    q = ca.MX.sym('q', N + M)
    f = 0.5 * ca.dot(x, h @ x) + ca.dot(q, x)
    solver = ca.nlpsol('sol', 'ipopt', {'x': x, 'p': q, 'f': f, 'g': e @ x}, opts)

    def solve(y, eta, init):
        q = np.r_[-A.T @ y[tr], np.full(M, eta)]
        v = init.reshape(-1)
        init = np.r_[v, np.abs(D @ v) + 0.001]
        now = time.time()
        r = solver(x0=init, p=q, lbg=-np.inf, ubg=0)
        z = np.array(r['x']).ravel()
        dual = np.array(r['lam_g']).ravel()
        grad = H @ z + q + E.T @ dual
        print('QP', solver.stats()['return_status'], solver.stats()['iter_count'], time.time() - now, 'stat', max(abs(grad)), 'viol', max(E @ z), 'comp', max(abs(dual * (E @ z))), flush=True)
        if not solver.stats()['success'] or max(abs(grad)) > 1e-05 or max(E @ z) > 1e-06 or (max(abs(dual * (E @ z))) > 1e-05) or (min(dual) < -1e-06):
            raise RuntimeError('QP KKT failure')
        return z[:N].reshape(n, K)
    return solve
