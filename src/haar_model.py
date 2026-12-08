"""A common Haar parent and POVM-dependent responses for isotropic qutrits."""
import numpy as np
from scipy.linalg import null_space
from scipy.special import roots_legendre


def model_constants():
    from fractions import Fraction as F
    a, b = F(302,9375), -F(36,3125)
    base = F(729,2500)
    return a, b, base, base+3*(a+b)


def preparation(effects):
    """Input is a single rank-one refinement; zero effects can be dropped."""
    effects = np.asarray(effects)
    alpha = np.trace(effects, axis1=-2, axis2=-1).real
    if np.any(alpha <= 0) or not np.allclose(effects.sum(axis=0),np.eye(3),atol=1e-12,rtol=0):
        raise ValueError("expected nonzero normalized effects")
    p = effects / alpha[:,None,None]
    if np.max(np.abs(p-p.conj().swapaxes(1,2))) > 1e-12 or np.max(np.abs(p@p-p)) > 1e-12:
        raise ValueError("rank-one Hermitian effects required")
    vec = p.reshape(-1,9)
    channel = vec.T @ (alpha[:,None]*vec.conj())
    a, b, _, _ = map(float,model_constants())
    g = np.linalg.solve(a*np.eye(9)+b*channel,(a+b)*vec.T).T.reshape(p.shape)
    return alpha, p, g


def responses(rays, alpha, p, g):
    u = np.einsum("ni,aij,nj->na",rays.conj(),p,rays).real
    h = np.where(u >= 2/5, u, 0.)
    residual = 1-h@alpha
    born = np.einsum("ni,aij,nj->na",rays.conj(),g,rays).real
    return (h+residual[:,None]*born)*alpha


def integrated_states(effects):
    """Independent tensor cubature. Integrate each summand in its own eigenbasis.

    Haar coordinates have independent phases, t~Beta(1,2), s~Uniform(0,1).
    Five phase nodes remove harmonics up to degree two in each angle. Four
    Legendre nodes per interval integrate surviving polynomials exactly in
    exact arithmetic. Rounding in this implementation is double precision.
    """
    alpha,p,g = preparation(effects)
    total = np.zeros_like(p,dtype=complex)
    nodes,w = roots_legendre(4)
    phases = np.exp(2j*np.pi*np.arange(5)/5)
    for j,proj in enumerate(p):
        axis = np.linalg.eigh(proj)[1][:,-1:]
        u = np.column_stack((axis,null_space(axis.conj().T)))
        for low,high,keep in ((0.,.4,False),(.4,1.,True)):
            t = (high+low)/2+(high-low)*nodes/2
            s = (1+nodes)/2
            T,S,Z,Y = np.meshgrid(t,s,phases,phases,indexing="ij")
            local = np.stack([np.sqrt(T),np.sqrt((1-T)*S)*Z,np.sqrt((1-T)*(1-S))*Y],axis=-1)
            rays = local.reshape(-1,3)@u.T
            q = np.einsum("ni,nj->nij",rays,rays.conj())
            measure = (high-low)*w[:,None,None,None]*(1-T)*w[None,:,None,None]/50
            weights = (measure*T).reshape(-1)
            if keep:
                total[j] += alpha[j]*np.einsum("n,nij->ij",weights,q)
            else:
                born = np.einsum("nij,aji->na",q,g).real
                total += alpha[:,None,None]*alpha[j]*np.einsum("n,na,nij->aij",weights,born,q)
    return total

