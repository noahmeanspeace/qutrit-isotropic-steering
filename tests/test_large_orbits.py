from itertools import product
import json
from pathlib import Path

import numpy as np

from scripts.search_large_orbits import (
    finite_family, grid_support, hesse_control, midpoint_rays, normalize_sdp_effects, rotations,
)


def test_shared_rotation_designs_are_unitary_distinct_and_balanced():
    first = rotations(83)
    repeated = rotations(83)
    test_matrix = np.array([[1, 0.3j, -0.2], [-0.3j, 2, 0.7], [-0.2, 0.7, 3]])
    for name, u in first.items():
        assert u.shape == (216, 3, 3)
        np.testing.assert_array_equal(u, repeated[name])
        adj = u.conj().transpose(0, 2, 1)
        assert np.max(abs(u @ adj - np.eye(3))) < 3e-14
        assert np.max(abs((u @ test_matrix @ adj).mean(axis=0)-2*np.eye(3))) < 3e-14
        flat = u.reshape(len(u), 9)
        overlaps = abs(flat @ flat.conj().T)
        np.fill_diagonal(overlaps, 0)
        assert overlaps.max() < 3-1e-8


def test_joint_born_rule_on_complex_rotated_effects():
    p = np.array([[0.5, -0.5j, 0], [0.5j, 0.5, 0], [0, 0, 0]])
    e = np.array([p, np.eye(3)-p])
    u = rotations(9)["haar_weyl"][::31]
    scores, white, slope = finite_family(e, e, u)
    bell = np.eye(3).ravel()/np.sqrt(3)
    for v in (0, 0.37, 1):
        rho = v*np.outer(bell, bell)+(1-v)*np.eye(9)/9
        joint = sum(np.trace(rho @ np.kron(r @ a @ r.conj().T, w))
                    for r, setting in zip(u, scores) for a, w in zip(e, setting))
        assert abs(joint - (white+v*slope)) < 2e-14
    assert abs(white-5/9) < 2e-14
    assert abs(slope-4/9) < 2e-14


def test_clean_solver_effects_preserves_complex_povm_to_residual_scale():
    p = np.array([[0.5, -0.5j, 0], [0.5j, 0.5, 0], [0, 0, 0]])
    raw = np.stack([p-1e-10*np.eye(3), np.eye(3)-p])
    effects, shift = normalize_sdp_effects(raw)
    assert 1e-10 <= shift < 1.001e-10
    assert np.linalg.eigvalsh(effects).min() > 0
    assert np.linalg.norm(effects.sum(axis=0)-np.eye(3)) < 2e-15
    assert np.max(abs(effects-raw)) < 2e-10


def test_blockwise_bounds_vs_explicit_strategy_spectra_and_direct_ray_scores():
    rng = np.random.default_rng(3014)
    raw = rng.normal(size=(3, 2, 3, 3)) + 1j*rng.normal(size=(3, 2, 3, 3))
    scores = (raw+raw.conj().swapaxes(-1, -2))/6
    # Independent evaluation enumerates every strategy and uses complex matrices.
    matrices = np.array([sum(scores[x, a] for x, a in enumerate(labels))
                         for labels in product(range(2), repeat=3)])
    exact_support = np.linalg.eigvalsh(matrices)[:, -1].max()
    rays = np.vstack([r for _, r in midpoint_rays(7, 13, 53)])
    assert rays.shape == (7**2*13**2, 3)
    assert np.max(abs(np.sum(abs(rays)**2, axis=1)-1)) < 2e-15
    direct = np.einsum("bi,lij,bj->bl", rays.conj(), matrices, rays).real.max(axis=1)
    for block in (47, 256):
        res = grid_support(scores, 7, 13, block)
        assert res["maximizing_grid_index"] == int(np.argmax(direct))
        assert abs(res["grid_lower"]-direct.max()) < 2e-14
        assert res["grid_lower"] <= exact_support+1e-14
        assert res["covered_upper"] >= exact_support-1e-14
        assert res["grid_lower"]-1e-14 <= res["grid_strategy_top_eigenvalue"] <= exact_support+1e-14
        assert res["spectral_width_sum"] >= np.ptp(np.linalg.eigvalsh(matrices), axis=1).max()-1e-14
        assert abs(res["fs_radius_squared_upper"]-(2*(np.pi/28)**2+(np.pi/13)**2)) < 1e-15


def test_fs_cover_at_coordinate_and_periodic_boundaries():
    nt, nf = 9, 31
    for a, b, p, q in product((0, 0.7, np.pi/2), (0, 0.21, np.pi/2),
                               (0, 1.3, 2*np.pi), (0, 2.1, 2*np.pi)):
        corners = np.array([a, b, p, q])
        counts = np.array([nt, nt, nf, nf])
        steps = np.array([np.pi/2, np.pi/2, 2*np.pi, 2*np.pi])/counts
        cell = np.clip(np.floor(corners/steps).astype(int), 0, counts-1)
        def ray(a, b, p, q):
            return np.array([np.cos(a), np.sin(a)*np.cos(b)*np.exp(1j*p),
                             np.sin(a)*np.sin(b)*np.exp(1j*q)])
        dot = abs(np.vdot(ray(*corners), ray(*((cell+0.5)*steps))))
        distance = np.arccos(min(1., dot))
        assert distance**2 <= 2*(np.pi/(4*nt))**2+(np.pi/nf)**2 + 1e-14


def test_hesse_negative_control_uses_raw_final_matrices_and_explicit_strategy():
    from src.orbit_search import coefficients, quadrature

    e, w, meta = hesse_control(quadrature(8, 302))
    root = Path(__file__).resolve().parents[1]
    cp = json.loads((root / meta["checkpoint"]).read_text(encoding="utf-8"))
    np.testing.assert_array_equal(e, np.array(cp["M_real"])+1j*np.array(cp["M_imag"]))
    np.testing.assert_allclose(coefficients(w), cp["w"], atol=2e-15, rtol=2e-15)
    assert meta["step"] == 2 and meta["outcome_indices_with_trace_below_1e-4"] == [0, 2, 5, 6, 8]
    assert meta["replay_training"] < 5/12 < meta["replay_heldout_mean"]
    s, white, slope = finite_family(e, w, rotations(170031)["clifford"])
    row = grid_support(s, 5, 12, save_strategy=True)
    point = row["explicit_grid_point"]
    z = np.array(point["ray"]["real"]) + 1j*np.array(point["ray"]["imag"])
    choices = point["zero_based_labels"]
    assert len(choices) == 216 and set(choices) <= set(range(9))
    direct = sum(np.vdot(z, group[a]@z).real for group, a in zip(s, choices))
    assert abs(row["grid_lower"]-direct) < 1e-13
    assert direct > white+(5/12)*slope
