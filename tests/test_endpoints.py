import mpmath as mp
import numpy as np
import sympy as sp
from scripts.verify_haar import audit
from src.assemblages import assemblage, direct_trace


def test_complex_unbalanced_four_effect_response_at_80_digits():
    result=audit()
    assert result["decimal_precision"]==80
    assert mp.mpf(result["max_frobenius_residual"]) < mp.mpf("1e-68")


def test_qutrit_werner_versus_isotropic_and_embedded_bounds():
    ray=np.array([1,1j,0])/np.sqrt(2)
    p=np.outer(ray,ray.conj())
    for model in ("isotropic","werner"):
        assert np.max(np.abs(assemblage(p,0,model)-np.eye(3)/9))<1e-15
        for v in (0,7/16,2/3,1):
            assert np.max(np.abs(assemblage(p,v,model)-direct_trace(p,v,model))) < 1e-15
    assert np.linalg.norm(assemblage(p,1,"isotropic")-p.T/3)<1e-15
    assert np.linalg.norm(assemblage(p,1,"werner")-(np.eye(3)-p)/6)<1e-15
    r=sp.Rational
    iso_f=r(2,3)*(r(1,2)+r(1,8))
    assert (9*iso_f-1)/8 == r(11,32)
    werner_f=-r(1,2)+2*r(1,8)
    assert (1-3*werner_f)/4 == r(7,16)

