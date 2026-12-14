"""Apply the proposed PLM procedure to the paired linear regression data."""
from __future__ import annotations
from pathlib import Path
import importlib
import sys
import time
import numpy as np
from common_dgp import generate_family


def load_core_and_runner(core_dir=None):
    if core_dir:
        p=Path(core_dir).expanduser().resolve()
        if not (p/'score_core.py').is_file():
            raise FileNotFoundError(f'No score_core.py in --core-dir {p}')
        # Add the optional core module directory.

        if str(p) not in sys.path: sys.path.append(str(p))
    try:
        importlib.import_module('score_core')
    except ImportError as exc:
        raise RuntimeError('Bundled score_core.py could not be imported. '
            'Check numpy/scipy/scikit-learn and joblib dependencies.') from exc
    # Import the local simulation runner.

    local=Path(__file__).resolve().parent
    if str(local) not in sys.path: sys.path.insert(0,str(local))
    runner=importlib.import_module('semiparametric_runner')
    if Path(runner.__file__).resolve().parent != local:
        raise RuntimeError('Loaded the wrong semiparametric_runner.py; use the runner in the comparison directory')
    return runner


def run_proposed_family(family:dict, Cs, *, core_dir=None, Bboot=500,R=5,
                        inner_jobs=1,mean_jobs=1):
    """Evaluate paired signal strengths using the PLM simulation runner."""
    runner=load_core_and_runner(core_dir)
    from dgp_semiparametric import spline_basis
    n=family['n'];p=family['p'];seed=family['seed'];tau0=family['tau0']
    rng=np.random.default_rng(int(seed)+99207)
    z=rng.uniform(0.,1.,n)
    Pi=spline_basis(z)
    X=family['X']
    O=family['Omega']
    Om=np.broadcast_to(O,(n,p,p))
    zero_mu_x=np.zeros_like(X)
    zero_mu_y=np.zeros(n)
    expected=tuple(float(c) for c in Cs)
    if any(c not in family['y'] for c in expected):raise ValueError('Missing Cs from common family')

    def same_data(*,seed,scenario,n,p,tau0,C_delta,structure):
        if (int(seed)!=family['seed'] or n!=family['n'] or p!=family['p']
             or abs(tau0-family['tau0'])>1e-12 or structure!='main'):
            raise ValueError('Proposed data adapter received inconsistent common DGP settings')
        c=float(C_delta)
        return dict(seed=int(seed),scenario='CommonLinear',n=n,p=p,tau0=tau0,
            C_delta=c,delta=float(c*np.sqrt(np.log(p)/n)),structure='main',
            k0=family['k0'],z=z,Pi=Pi,X=X,Y=family['y'][c],
            muX=zero_mu_x,muY=zero_mu_y,g=zero_mu_y,
            Omega=Om,beta_reference=family['beta0']+(1-tau0)*c*family['delta_unit'],
            rho_x=family['rho_x'])

    # Temporarily bind the paired data generator.
    saved=runner.generate_semiparametric_dataset
    runner.generate_semiparametric_dataset=same_data
    try:
        out=runner.run_conditions(seed=int(seed),scenario='CommonLinear',
            conditions=[(float(c),'main') for c in expected],
            n=n,p=p,tau0=tau0,R=R,Bboot=Bboot,
            inner_jobs=inner_jobs,mean_jobs=mean_jobs)
    finally:
        runner.generate_semiparametric_dataset=saved
    if len(out)!=len(expected):raise RuntimeError('Unexpected Proposed result count')
    return {float(c):result for c,result in zip(expected,out)}
