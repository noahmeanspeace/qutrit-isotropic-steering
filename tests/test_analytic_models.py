import mpmath as mp
import numpy as np
import sympy as sp
from src.haar_model import model_constants, preparation, responses, integrated_states
from src.mub_exact import symbolic_baseline


def test_exact_primal_marginals_and_dual_spectrum():
    assert symbolic_baseline() == {0:9, 1:72}


def test_truncated_haar_moments_symbolic_and_quadrature():
    t = sp.symbols("t")
    c = sp.Rational(2,5)
    forms = [(1-t)**2/6+t*(1-t), t**2+(1-t)**2/3-2*t*(1-t)]
    a,b,vbase,v = model_constants()
    exact = [sp.integrate(2*t*(1-t)*z,(t,0,c)) for z in forms]
    assert exact == [a,b]
    assert sp.integrate(3*t*(1-t)*(3*t-1),(t,c,1)) == vbase
    assert v == sp.Rational(4421,12500)
    with mp.workdps(70):
        cut = mp.mpf(2)/5
        for z,goal in zip(forms,[a,b]):
            f = sp.lambdify(t,z,"mpmath")
            val = mp.quad(lambda x: 2*x*(1-x)*f(x),[0,cut])
            assert abs(val-mp.mpf(goal.numerator)/goal.denominator) < mp.mpf("1e-65")


def test_common_haar_parent_direct_assemblage():
    rng = np.random.default_rng(914356)
    rays = rng.normal(size=(200,3))+1j*rng.normal(size=(200,3))
    rays /= np.linalg.norm(rays,axis=1)[:,None]
    v = float(model_constants()[3])
    for n in (3,4,7,9):
        u,_ = np.linalg.qr(rng.normal(size=(n,3))+1j*rng.normal(size=(n,3)))
        effects = np.einsum("ai,aj->aij",u,u.conj())
        alpha,p,g = preparation(effects)
        assert np.linalg.eigvalsh(g).min() > -1e-13
        assert np.linalg.norm(np.einsum("a,aij->ij",alpha,g)-np.eye(3)) < 2e-14
        probs = responses(rays,alpha,p,g)
        assert probs.min() >= -1e-13 and np.max(np.abs(probs.sum(axis=1)-1)) < 2e-14
        reconstructed = integrated_states(effects)
        target = v*effects/3+(1-v)*alpha[:,None,None]*np.eye(3)/9
        assert np.max(np.abs(reconstructed-target)) < 3e-14

