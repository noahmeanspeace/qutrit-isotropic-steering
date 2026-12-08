from itertools import product
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mpmath as mp
import numpy as np
import pytest

from src.assemblages import direct_trace, mub_effects
from src.finite_sdp import solve_finite
from src.seesaw_search import (crossing, initial_witness, make_seed, measurement_response,
                               optimize_witness, povm_residuals, score_line, separate)


@pytest.mark.parametrize("kind,k", [("projective3", 3), ("extremal4", 4), ("hesse9", 9),
                                    ("orbit5", 5), ("split_mub", 4), ("cp2_design", 12)])
def test_seed_structure(kind, k):
    groups = make_seed(kind, 2, 106)
    assert np.array_equal(groups, make_seed(kind, 2, 106))
    assert not np.allclose(groups[0], groups[1])
    for g in groups:
        assert g.shape == (k, 3, 3)
        assert np.linalg.norm(g.sum(axis=0)-np.eye(3)) < 5e-14
        assert np.abs(np.linalg.eigvalsh(g)[:, :-1]).max() < 4e-15
        traces = np.trace(g, axis1=1, axis2=2).real
        assert traces.min() > 1e-4
        if kind in ("extremal4", "split_mub", "projective3", "orbit5"):
            assert np.linalg.matrix_rank(g.reshape(k, 9), tol=1e-10) == k
        p = g / traces[:, None, None]
        if kind == "hesse9":
            gram = np.einsum("aij,bji->ab", p, p)
            assert np.max(np.abs(gram - (np.ones((9, 9))+3*np.eye(9))/4)) < 3e-14
        if kind in ("cp2_design", "hesse9"):
            swap = np.eye(9).reshape(3, 3, 3, 3).swapaxes(0, 1).reshape(9, 9)
            moment = sum(np.kron(a, a) for a in p)/k
            assert np.linalg.norm(moment-(np.eye(9)+swap)/12) < 3e-14


def test_oracle_against_independent_exhaustive_high_precision():
    groups = make_seed("extremal4", 3, 358)
    scores = [g[:k] for g, k in zip(groups, [4, 2, 3])]
    scores[0] = scores[0] - np.arange(4)[:, None, None]*3*np.eye(3)
    expected = []
    with mp.workdps(45):
        for row in product(*[range(len(g)) for g in scores]):
            a = mp.zeros(3)
            for s, i in zip(scores, row):
                a += mp.matrix(s[i].tolist())
            expected.append((float(mp.eighe(a, eigvals_only=True)[2]), row))
    expected.sort(reverse=True)
    for limit in (0, 100):
        oracle = separate(scores, enum_limit=limit, batch=2, keep=3)
        assert oracle.evaluated+oracle.pruned == prod(map(len, scores)) == 24
        assert abs(oracle.maximum-expected[0][0]) < 1e-13
        assert oracle.choices == [r for _, r in expected[:3]]
        if limit == 0:
            assert oracle.pruned > 0


def test_full_witness_direct_partial_trace_and_strict_variational_gain():
    groups = make_seed("extremal4", 2, 802)
    scores, _ = initial_witness(groups, 100)
    scores, _, info = optimize_witness(groups, scores)
    value = crossing(groups, scores)
    assert info["masters"][0]["status"] == "Solved"
    white, slope = score_line(groups, scores)
    for v in (0., 0.42, value, 1.):
        direct = sum(np.trace(s @ direct_trace(e, v)).real
                     for g, group_scores in zip(groups, scores) for e, s in zip(g, group_scores))
        assert abs(direct-(white+v*slope)) < 4e-14
    changed = measurement_response(groups, scores, value)
    assert povm_residuals(changed)["completeness"] < 3e-14
    assert crossing(changed, scores) < value-1e-5
    assert separate(scores).maximum <= 1e-12


def test_mub_oracle_symbolic_extremum():
    import sympy as sp
    groups = mub_effects()
    s, oracle = initial_witness(groups, 100)
    row = oracle.choices[0]
    w = (-1+sp.sqrt(3)*sp.I)/2
    powers = [1, w, w.conjugate()]
    matrix = sp.zeros(3)
    matrix[row[0], row[0]] = 1
    for b, a in enumerate(row[1:]):
        ket = sp.Matrix([powers[(b*j*j+a*j)%3] for j in range(3)])
        matrix += ket.conjugate()*ket.T/3
    t = sp.Symbol("t")
    assert sp.simplify(matrix.applyfunc(sp.simplify).charpoly(t).as_expr()-(t-1)*(t*t-3*t+1)) == 0
    root = sp.simplify(((3+sp.sqrt(5))/2-sp.Rational(4, 3))*3/8)
    observed = crossing(groups, s)
    assert abs(observed-float(root.evalf(45))) < 1e-11
    full_witness, _, info = optimize_witness(groups, s)
    assert info["masters"][0]["status"] == "Solved"
    assert abs(crossing(groups, full_witness)-solve_finite(groups)["visibility"]) < 1e-7


def test_checkpoint_resume_and_bounded_master(monkeypatch):
    from scripts import run_search
    with TemporaryDirectory(dir=run_search.ROOT/"checkpoints") as directory:
        root = Path(directory)
        (root/"checkpoints").mkdir()
        (root/"results").mkdir()
        monkeypatch.setattr(run_search, "ROOT", root)
        args = SimpleNamespace(seed=73, label="test", iterations=0, enum_limit=10, cap=24,
                               rounds=2, response_steps=3)
        run_search.run_case("projective5x3", args)
        seed_path, = (root/"checkpoints").glob("*.json")
        # Verify resumability of snapshots generated before the SCS retry was added.
        old = json.loads(seed_path.read_text())
        old["config"]["schema"] = 1
        old["config"].pop("clarabel_tolerance")
        old["config"].pop("scs_retry_tolerance")
        seed_path.write_text(json.dumps(old), encoding="utf-8")
        seed_content = seed_path.read_bytes()
        args.iterations = 1
        with run_search.label_lock(args.label):
            with pytest.raises(RuntimeError, match="writing label"):
                with run_search.label_lock(args.label):
                    raise AssertionError("concurrent writer admitted")
            run_search.run_case("projective5x3", args)
        info = json.loads((root/"results"/"search-test.json").read_text())
        first, last = info["rows"]
        assert seed_path.read_bytes() == seed_content
        assert last["crossing"] <= first["crossing"]+1e-12
        assert last["method"] == "branch_and_bound" and last["strategies"] == 243
        assert last["active_cones"] <= args.cap and last["master_solves"] == 2
        obj = json.loads((root/last["checkpoint"]).read_text())
        assert obj["previous_schema"] == 1
        f, m = run_search.unpack(obj["F"]), run_search.unpack(obj["M"])
        assert abs(crossing(m, [-g for g in f])-last["crossing"]) < 2e-14
        assert min(np.linalg.eigvalsh(sum(g[a] for g, a in zip(f, row)))[0]
                   for row in product(range(3), repeat=5)) > -2e-12
        run_search.handoff()
        audit = json.loads((root/"results"/"search-handoff.json").read_text())
        check = audit["audits"][audit["selection"]["overall"]]
        assert check["all_strategies_enumerated"] == 243 and not audit["triggered"]
        args.seed += 1
        with pytest.raises(ValueError, match="configuration"):
            run_search.run_case("projective5x3", args)


def test_scs_fallback_reproduces_complex_mub_threshold(monkeypatch):
    import clarabel
    groups = mub_effects()
    reference, _ = initial_witness(groups, 100)
    monkeypatch.setattr(clarabel, "DefaultSolver", lambda *args: SimpleNamespace(
        solve=lambda: SimpleNamespace(x=None, status="AlmostSolved")))
    scores, _, info = optimize_witness(groups, reference)
    master, = info["masters"]
    assert master["status"] == "AlmostSolved -> SCS solved"
    assert abs(master["repaired_crossing"]-crossing(groups, reference)) < 8e-6
    assert separate(scores, enum_limit=0).maximum < 1e-12


def test_mixed_inheritance_and_plane_separation():
    from src.seesaw_search import child_commutator, optimize_bundle
    groups = make_seed("split_parent2", 8, 2512)
    parents = make_seed("mub_packs", 8, 2512)
    assert [len(g) for g in groups] == [3, 4, 3, 3, 3, 4, 3, 3]
    for x in (1, 5):
        assert 1e-4 < child_commutator(groups[x]) < 0.025
        assert np.linalg.matrix_rank(groups[x].reshape(4, 9), tol=1e-9) == 4
    inherited, oracle = initial_witness(groups, 32, parents)
    original, original_oracle = initial_witness(parents, 32)
    assert abs(oracle.maximum-original_oracle.maximum) < 2e-13
    for x, g in enumerate(groups):
        if len(g) == 4:
            assert np.array_equal(inherited[x][0], inherited[x][1])
        else:
            assert np.linalg.norm(original[x]-inherited[x]) < 1e-12
    subset = [groups[1], groups[5]]
    witness, _ = initial_witness(subset, 32, [parents[1], parents[5]])
    proposal, _, log = optimize_bundle(subset, witness, rounds=3, plane_cap=64, min_split_signal=0.001)
    assert all(r["status"]=="HiGHS 0" and r["planes"] <= 64 for r in log["masters"])
    assert crossing(subset, proposal) < crossing(subset, witness)-1e-5
    assert max(np.linalg.eigvalsh(a+b)[-1] for a in proposal[0] for b in proposal[1]) <= 1e-12
    assert min(np.linalg.norm(s[0]-s[1]) for s in proposal) > 0.00099
