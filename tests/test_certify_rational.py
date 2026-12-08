import json
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
import sympy as sp

from scripts.generate_rational_controls import tetrahedral_control
from src.certify_rational import _psd, certify_candidate


def unpack(matrix):
    return sp.Matrix([[sp.Rational(r) + sp.I*sp.Rational(i) for r, i in row]
                      for row in matrix])


def floats(family):
    return [[np.array(unpack(h), dtype=complex) for h in setting] for setting in family]


@pytest.mark.parametrize("n,v,score", [(2, "9/10", "-7/60"), (3, "7/8", "-1/8")])
def test_published_genuine_nonprojective_controls(n, v, score):
    cert, report = certify_candidate(*tetrahedral_control(n), v, role="control")
    path = Path(__file__).resolve().parents[1] / "certificates" / f"control_tetrahedral_{n}x4.json"
    assert cert == json.loads(path.read_text(encoding="utf-8"))
    assert cert["schema"] == "qutrit-steering-rational-v1"
    assert (cert["model"], cert["role"], cert["v"]) == ("isotropic", "control", v)
    assert (report.strategies, report.objective) == (4**n, Q(score))
    assert report.witness_shift == 0 and report.povm_shifts == (0,)*n
    projectors = []
    for setting in cert["M"]:
        effects = [unpack(h) for h in setting]
        assert sum(effects, sp.zeros(3)) == sp.eye(3)
        rays = [sp.Rational(4, 3)*h for h in effects]
        for p in rays:
            assert p.H == p and p*p == p and p.trace() == 1
        for p, q in combinations(rays, 2):
            assert (p*q).trace() == sp.Rational(1, 9)
        for earlier in projectors:
            assert max((p*q).trace() for p in rays for q in earlier) == sp.Rational(5, 9)
        projectors.append(rays)
    # Replay the serialized representation with an unrelated grid.
    replay, exact = certify_candidate(cert["M"], cert["F"], v, role="control", grid=7)
    assert replay == cert and exact == report


def test_symbolic_score_from_bipartite_density_and_visibility_endpoints():
    # Contract the full 9x9 state symbolically with the joint observable.
    v = sp.symbols("v", real=True)
    bell = sp.eye(3).reshape(9, 1)
    rho = v*(bell*bell.H)/3 + (1-v)*sp.eye(9)/9
    m, f = tetrahedral_control(2)
    obs = sum((sp.kronecker_product(unpack(a), unpack(b))
               for mx, fx in zip(m, f) for a, b in zip(mx, fx)), sp.zeros(9))
    objective = sp.expand((rho*obs).trace())
    assert objective == sp.Rational(13, 12) - 4*v/3
    _, pure = certify_candidate(m, f, 1, role="control")
    assert pure.objective == objective.subs(v, 1) == -Q(1, 4)
    with pytest.raises(ValueError, match="13/12 must be strictly negative"):
        certify_candidate(m, f, 0, role="control")
    zero = Q(13, 16)
    delta = Q(1, 10**40)
    for nonnegative in (zero, zero - delta):
        with pytest.raises(ValueError, match="strictly negative"):
            certify_candidate(m, f, nonnegative, role="control")
    _, tiny = certify_candidate(m, f, zero + delta, role="control")
    assert tiny.objective == -4*delta/3


def test_float_repair_ragged_settings_all_strategies_at_75_digits():
    m, f = map(floats, tetrahedral_control(2))
    # Split one outcome to exercise a rectangular 4 x 5 strategy product.
    m[1][0] /= 2
    m[1].append(m[1][0].copy())
    f[1].append(f[1][0].copy())
    m[0][0] -= 0.0001*np.eye(3)
    m[0][0][2, 1] += 0.00002j   # Hermiticity and completeness also violated
    f[0][-1] -= 0.025*np.eye(3)  # A late strategy forces a witness shift
    assert np.linalg.eigvalsh(m[0][0]).min() < -1e-5
    assert any(np.linalg.eigvalsh(f[0][-1] + b).min() < 0 for b in f[1])
    cert, report = certify_candidate(m, f, "9/10", role="control", grid=10**7)
    assert report.strategies == 20 and report.witness_shift > 0
    assert report.povm_shifts[0] > 0 and report.povm_shifts[1] == 0
    assert report.objective < -Q(1, 10)

    def mp_matrix(h):
        return mp.matrix([[mp.mpc(mp.mpf(r), mp.mpf(i)) for r, i in row] for row in h])

    with mp.workdps(75):
        ms = [[mp_matrix(h) for h in s] for s in cert["M"]]
        fs = [[mp_matrix(h) for h in s] for s in cert["F"]]
        tol = mp.mpf("1e-68")
        for setting in ms:
            assert mp.norm(sum(setting, mp.zeros(3)) - mp.eye(3)) < tol
            for h in setting:
                assert mp.norm(h - h.H) < tol
                assert min(mp.eighe(h, eigvals_only=True)) > -tol
        for selected in product(*fs):
            total = sum(selected, mp.zeros(3))
            assert min(mp.eighe(total, eigvals_only=True)) > -tol
        # Full joint Born rule, independent of the packed transpose formula.
        ket = mp.matrix([1, 0, 0, 0, 1, 0, 0, 0, 1])
        rho = mp.mpf("0.9")*ket*ket.H/3 + mp.eye(9)/90
        score = mp.mpc(0)
        for setting, witnesses in zip(ms, fs):
            for a, b in zip(setting, witnesses):
                score += sum(rho[3*i+j, 3*k+l]*a[k,i]*b[l,j]
                             for i, j, k, l in product(range(3), repeat=4))
        assert abs(score - mp.mpf(str(report.objective))) < tol


def test_infeasible_negative_witness_cannot_pass_after_repair():
    m, f = tetrahedral_control(2)
    bad = [[-np.eye(3)*0.001 for _ in s] for s in f]
    with pytest.raises(ValueError, match="objective 0 must be strictly negative"):
        certify_candidate(m, bad, "9/10", role="control")


def test_psd_nonleading_minor_and_complex_determinant():
    scale = 10**50
    for entries, expected in [
        ((0, 1, 1, 0, 0, 0, 0, 0, 2), False),  # det=0, minor {1,2}<0
        ((1, 1, 1, 0, 1, 1, 0, 0, 1), False),  # only det<0
        ((1, 1, 1, 0, 1, 1, 0, 0, -1), True),  # rank one
    ]:
        a, b, c, x, y, u, v, z, w = h = tuple(i*scale for i in entries)
        matrix = sp.Matrix([[a, x+sp.I*y, u+sp.I*v], [x-sp.I*y, b, z+sp.I*w],
                            [u-sp.I*v, z-sp.I*w, c]])
        assert matrix.is_positive_semidefinite is expected
        assert _psd(h) is expected


@pytest.mark.parametrize("v,role,grid,error", [
    ("5/12", "advantage", 10, "v < 5/12"),
    ("9/10", "advantage", 10, "v < 5/12"),
    ("9/10", "target", 10, "role"), ("11/10", "control", 10, "visibility"),
    (0.9, "control", 10, "exact rational"), ("9/10", "control", 0, "grid"),
])
def test_role_visibility_grid_gate(v, role, grid, error):
    with pytest.raises(ValueError, match=error):
        certify_candidate([], [], v, role=role, grid=grid)


def test_bad_shape_and_nonfinite_entries():
    m, f = map(floats, tetrahedral_control(2))
    for inputs in (([], []), (m[:1], f), ([[]], [[]]), (m, [f[0], f[1][:2]])):
        with pytest.raises(ValueError, match="matching nonempty"):
            certify_candidate(*inputs, "9/10", role="control")
    m[1][2] = np.eye(2)
    with pytest.raises(ValueError, match="3 by 3"):
        certify_candidate(m, f, "9/10", role="control")
    m[1][2] = np.eye(3, dtype=complex)
    for value in (np.nan, complex(1, np.inf)):
        m[1][2][1, 1] = value
        with pytest.raises(ValueError, match="non-finite"):
            certify_candidate(m, f, "9/10", role="control")
