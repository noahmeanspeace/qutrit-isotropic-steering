"""Explore all unitary rotations of one POVM via the common Haar-parent support."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from scipy.stats import qmc
import clarabel

from .finite_sdp import hermitian_basis, cone_coords


def orthobasis():
    b = hermitian_basis()
    return b / np.linalg.norm(b,axis=(1,2))[:,None,None]


def coefficients(h):
    return np.einsum("...ij,bji->...b",h,orthobasis()).real


def quadrature(exponent, seed):
    u = qmc.Sobol(4,scramble=True,seed=seed).random_base2(exponent)
    r = np.sqrt(1-u[:,0])
    rays = np.stack([np.sqrt(1-r),np.sqrt(r*u[:,1])*np.exp(2j*np.pi*u[:,2]),
                     np.sqrt(r*(1-u[:,1]))*np.exp(2j*np.pi*u[:,3])],axis=1)
    orbit = np.concatenate([np.roll(rays*np.exp(2j*np.pi*k*np.arange(3)/3),j,axis=1)
                            for k in range(3) for j in range(3)])
    return coefficients(np.einsum("ni,nj->nij",orbit,orbit.conj()))


def scores(e):
    white = np.trace(e,axis1=1,axis2=2).real[:,None,None]*np.eye(3)/9
    return coefficients(white),coefficients(e/3-white)


def fit_witness(e, samples, previous=None):
    white,slope = scores(e)
    # Subtract the last witness from all outcomes and impose slope exactly one.
    s = slope[:-1].ravel()
    ss = s@s
    if previous is None:
        previous = coefficients(e)/np.maximum(np.trace(e,axis1=1,axis2=2).real[:,None],1e-12)
    start = (previous[:-1]-previous[-1]).ravel()
    start += (1-s@start)*s/ss
    def unpack(z):
        w = z+(1-s@z)*s/ss
        return np.vstack((w.reshape(-1,9),np.zeros(9)))
    counts = []
    for temp in (0.025,0.005,0.001):
        def objective(z):
            w = unpack(z)
            overlaps = samples@w.T / temp
            p = softmax(overlaps,axis=1)
            grad = (p.T@samples/len(samples)-white)[:-1].ravel()
            loss = temp*logsumexp(overlaps,axis=1).mean()-np.sum(white*w)
            return loss, grad-s*(s@grad/ss)
        out = minimize(objective,start,method="L-BFGS-B",jac=True,
                       options=dict(maxiter=65,ftol=1e-11,gtol=2e-7))
        start = out.x
        counts.append(dict(temperature=temp,iterations=int(out.nit),success=bool(out.success)))
    return unpack(start),counts


def orbit_ratio(e,w,samples):
    white,slope=scores(e)
    return float(((samples@w.T).max(axis=1).mean()-np.sum(w*white))/np.sum(w*slope))


def optimal_effects(w,v):
    """Small discrimination SDP over all POVMs, including variable effect ranks."""
    n = len(w)
    b = orthobasis()
    mat = np.einsum("ab,bij->aij",w,b)
    g = v*mat+(1-v)*np.trace(mat,axis1=1,axis2=2).real[:,None,None]*np.eye(3)/3
    pack = np.array([cone_coords(h) for h in b]).T
    a = sparse.vstack([sparse.kron(np.ones((1,n)),sparse.eye(9)),
                       -sparse.kron(sparse.eye(n),pack)],format="csc")
    cfg = clarabel.DefaultSettings()
    cfg.max_threads = 1
    cfg.verbose = False
    cones = [clarabel.ZeroConeT(9)]+[clarabel.PSDTriangleConeT(6) for _ in w]
    sol = clarabel.DefaultSolver(sparse.csc_matrix((9*n,9*n)),-coefficients(g).ravel(),a,
                                 np.r_[coefficients(np.eye(3)),np.zeros(21*n)],cones,cfg).solve()
    if str(sol.status)!="Solved":
        raise RuntimeError(str(sol.status))
    return np.einsum("ab,bij->aij",np.asarray(sol.x).reshape(-1,9),b)

