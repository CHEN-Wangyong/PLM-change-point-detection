"""Python implementation of Liu, Zhang and Liu (2026), Statistica Sinica, Bootstrap-II.

DOI: 10.5705/ss.202023.0212. Equations (2.5)–(2.6), (2.9), (2.15), (2.18)–(2.25)."""
import os
for _v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_v] = '1'
import math
import numpy as np
from sklearn.linear_model import Lasso



def fit_lasso(x, y, lam):
    # sklearn minimizes ||y-Xb||^2/(2*m)+alpha*||b||_1, as in (2.9).
    return Lasso(alpha=float(lam), fit_intercept=False, max_iter=12000,
                 tol=1e-7, selection='cyclic').fit(x,y).coef_


def theta_nodewise(x, c_node):
    n,p=x.shape
    theta=np.zeros((p,p), dtype=float)
    lam=float(c_node)*np.sqrt(np.log(max(p,2))/n)
    for j in range(p):
        mask=np.arange(p)!=j
        gam=fit_lasso(x[:,mask], x[:,j], lam)
        resid=x[:,j]-x[:,mask]@gam
        tau2=float(np.mean(resid**2)+lam*np.abs(gam).sum())
        if tau2 <= 1e-12: raise ValueError(f'Non-positive nodewise tau2 for j={j}')
        theta[j,j]=1/tau2
        theta[j,mask]=-gam/tau2
    omega=theta@(x.T@x/n)@theta.T
    if np.any(np.diag(omega)<=0): raise ValueError('Nonpositive omega diagonal')
    return theta,np.diag(omega)


def scan_debiased(x,y,theta,ks,c_seg):
    # Distinct lambda_1(k), lambda_2(k) for every split, including bootstrap refits.
    n,p=x.shape
    dl=np.empty((len(ks),p)); l=np.empty_like(dl); r=np.empty_like(dl)
    penalty=np.empty((len(ks),2))
    for i,k in enumerate(ks):
        a1=float(c_seg)*np.sqrt(np.log(max(p,2))/k)
        a2=float(c_seg)*np.sqrt(np.log(max(p,2))/(n-k))
        b1=fit_lasso(x[:k],y[:k],a1)
        b2=fit_lasso(x[k:],y[k:],a2)
        d1=b1+theta@(x[:k].T@(y[:k]-x[:k]@b1))/k
        d2=b2+theta@(x[k:].T@(y[k:]-x[k:]@b2))/(n-k)
        dl[i]=d1-d2; l[i]=b1; r[i]=b2
        penalty[i]=a1,a2
    return dl,l,r,penalty


def empirical_critical(boot, alpha):
    # Eq. (2.24): inf{t: count(T*_b<=t)/(B+1) >= 1-alpha}
    b=len(boot)
    rank=int(math.ceil((b+1)*(1-alpha)))
    if rank > b:
        raise ValueError('B too small for Eq. (2.24) at this alpha')
    return float(np.sort(boot)[rank-1]),rank


def statistic(x,y,B,seed,trim,step,c_node,c_seg,alpha):
    n,p=x.shape
    ks=np.arange(max(1,int(math.ceil(n*trim))),
                 min(n-1,int(math.floor(n*(1-trim))))+1,step,dtype=int)
    if len(ks)==0: raise ValueError('Empty scan grid')
    rng=np.random.default_rng(seed)
    theta,omega=theta_nodewise(x,c_node)
    D,L,R,pen=scan_debiased(x,y,theta,ks,c_seg)
    weights=np.sqrt(n)*(ks/n)*(1-ks/n)
    # Eq. (2.18) uses the unstandardized full-set argmax.
    loc=int(np.argmax(np.max(weights[:,None]*np.abs(D),axis=1)))
    khat=int(ks[loc]); b1=L[loc]; b2=R[loc]
    fit=np.r_[x[:khat]@b1,x[khat:]@b2]
    sigma2=float(np.mean((y-fit)**2))  # Eq. (2.19); NO df correction
    if sigma2<=1e-12: raise ValueError('Nonpositive estimated error variance')
    denom=np.sqrt(sigma2*omega)
    tg=float(np.max(weights[:,None]*np.abs(D)/denom))
    # Equation (2.23): centered signal statistic.
    fac=np.where(ks<=khat,(n-khat)/(n-ks),khat/ks)
    signal=fac[:,None]*(b1-b2)[None,:]
    boot=np.empty(B)
    for b in range(B):
        yb=fit+rng.normal(0,np.sqrt(sigma2),size=n)  # Eq. (2.21)
        db,_,_,_=scan_debiased(x,yb,theta,ks,c_seg)  # Eq. (2.22), FULL REFIT
        boot[b]=np.max(weights[:,None]*np.abs(db-signal)/denom)  # Eq. (2.23)
    critical,rank=empirical_critical(boot,alpha)
    reject=bool(tg>=critical)  # Eq. (2.25), including equality
    # Diagnostic p-value only; not used to decide rejection.
    p_diagnostic=float((1+np.count_nonzero(boot>=tg))/(B+1))
    return dict(T_G=tg,critical=critical,critical_order_rank=rank,
                reject=reject,p_diagnostic=p_diagnostic,khat=khat,
                sigma2=sigma2,lambda_node=c_node*np.sqrt(np.log(max(p,2))/n),
                lambda_left_at_khat=float(pen[loc,0]),
                lambda_right_at_khat=float(pen[loc,1]),B=B)
