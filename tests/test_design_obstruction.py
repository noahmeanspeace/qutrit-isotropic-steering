import numpy as np
import sympy as s
from src.orbit_search import quadrature
from scripts.run_orbits import seed_povm


def test_sic_quadratic_response_and_integral():
    e=seed_povm("hesse")
    p=3*e
    moment=sum(np.kron(q,q) for q in p)/3
    swap=np.eye(9).reshape(3,3,3,3).swapaxes(0,1).reshape(9,9)
    assert np.max(np.abs(moment-(np.eye(9)+swap)/4))<1e-14
    t,z=s.symbols("t z",real=True)
    den=s.integrate(2*(1-t)*(t-z)**2,(t,0,1))
    num=s.integrate(2*t*(1-t)*(t-z)**2,(t,0,1))
    v=s.factor((3*num/den-1)/2)
    assert v.subs(z,s.Rational(1,6))==s.Rational(7,15)>s.Rational(5,12)
    assert s.simplify(v.subs(z,(4-s.sqrt(6))/10)-(2+3*s.sqrt(6))/20)==0


def test_haar_point_rule_is_a_one_design():
    q=quadrature(5,7123)
    from src.orbit_search import coefficients
    assert np.max(np.abs(q.mean(axis=0)-coefficients(np.eye(3)/3)))<1e-14

