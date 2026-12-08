import json
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import certify_search, run_search
from scripts.certify_search import (BASELINE, TRIGGER, load_checkpoint, nonprojective_evidence,
                                    run, select_jobs, trial_parameters)
from scripts.generate_rational_controls import tetrahedral_control
from scripts.run_search import crossing, pack
from src.independent_verifier import verify_file


def row(name, value, sizes, iteration=1):
    active = [i for i, count in enumerate(sizes) if count > 3]
    return dict(checkpoint=f"search-fixture.{name}.{iteration:04d}.json", crossing=value,
                outcomes=sizes, non_pvm_settings=len(active), iteration=iteration,
                original_inequivalence={"settings": active[:2]} if len(active) >= 2 else None)


def test_strict_trigger_and_two_best_distinct_control_slots():
    a = row("first", TRIGGER - Fraction(1, 10**20), [3]*8)
    b = row("second", Fraction(2, 5), [4]*6)
    best = row("eight", 0.4777, [3]*8)
    six = row("six", 0.52, [4]*6)
    fall = row("three", 0.50, [4]*3)
    mixed = row("two-split", 0.46, [4, 3, 3, 3, 4, 3, 3, 3])
    one = row("one-split", 0.45, [4] + [3]*7)
    repeated = dict(mixed, crossing=0.44, original_inequivalence=None)
    boundary = row("boundary", TRIGGER, [9]*2)
    jobs = select_jobs([a, b, boundary, best, row("older", 0.48, [3]*8), six, fall])
    assert [(r, role) for r, role, _ in jobs] == [
        (b, "advantage"), (a, "advantage"), (best, "control"), (six, "control")]
    for r in (a, b):
        assert all(r["crossing"] < v < BASELINE for v, _ in trial_parameters(r["crossing"], "advantage"))
    with pytest.raises(ValueError, match="outside strict"):
        trial_parameters(TRIGGER, "advantage")
    assert trial_parameters(best["crossing"], "control")[0][0] == Fraction(478, 1000)
    assert select_jobs([one, repeated, fall, mixed, six]) == [
        (mixed, "control", "control_search_nonprojective.json")]
    assert select_jobs([fall, one, repeated]) == []


def test_pair_witness_excludes_relabels_rotations_and_negligible_outcomes():
    m, _ = tetrahedral_control(2)
    assert nonprojective_evidence([m[0], m[1][::-1]], original=True) == (2, None)
    small = np.zeros((2, 3, 3, 2))
    small[0, 0, 0, 0] = 1e-14
    assert nonprojective_evidence([m[0], list(m[1][:2]) + list(small)], original=True) == (1, None)
    # Equal effect traces, unequal Hilbert-Schmidt products.
    quarter = np.zeros((4, 3, 3, 2))
    quarter[..., 0] = np.eye(3)/4
    count, pair = nonprojective_evidence([m[0], quarter], original=True)
    assert count == 2 and pair["invariant"] == "real_hilbert_schmidt_products"
    assert Fraction(pair["absolute_gap"]) > 0
    assert nonprojective_evidence([m[0], m[1], quarter], original=False, pair=[0, 1]) == (3, None)


def write_fixture(directory, case, n, shift):
    m, f = tetrahedral_control(2)

    def complex_groups(family):
        arrays = [np.asarray(group, dtype=float) for group in family]
        return [a[..., 0] + 1j*a[..., 1] for a in arrays]

    groups, dual = complex_groups(m), [h - shift*np.eye(3) for h in complex_groups(f)]
    if n == 5:
        groups[1][0] /= 2
        groups[1] = np.concatenate([groups[1], groups[1][:1]])
        dual[1] = np.concatenate([dual[1], dual[1][:1]])
        basis = np.array([np.diag(e) for e in np.eye(3)], dtype=complex)
        groups.extend([basis]*3)
        dual.extend([np.zeros_like(basis)]*3)
    v = crossing(groups, [-h for h in dual])
    meta = dict(case=case, crossing=v, settings=n, outcomes="x".join(str(len(g)) for g in groups),
                strategies=int(np.prod([len(g) for g in groups])), iteration=1)
    file = directory / f"search-fixture.{case}.0001.json"
    file.write_text(json.dumps(dict(M=pack(groups), F=pack(dual), summary=meta)), encoding="utf-8")
    return file


def test_batch_rejects_false_trigger_and_replays_control_from_bytes():
    # Source with a deliberately shifted, infeasible F has a floating crossing
    # below the trigger. Run the real repair and independent verification.
    local = Path(__file__).resolve().parents[1] / "checkpoints"
    with TemporaryDirectory(dir=local) as temp:
        root = Path(temp)
        for name in ("certificates", "results", "checkpoints"):
            (root/name).mkdir()
        source = write_fixture(root/"checkpoints", "mixed", 5, 0)
        write_fixture(root/"checkpoints", "baddual", 2, 11/40)
        ledger = run(root)
        assert ledger["input_errors"] == [] and ledger["finite_candidates"] == 2
        assert ledger["advantage_triggered"] == 1
        assert ledger["verified_counts"] == {"control": 1, "advantage": 0}
        failed, passed = ledger["jobs"]
        assert failed["status"] == "FAIL" and failed["role"] == "advantage"
        assert all("strictly negative" in trial["rejection"] for trial in failed["attempts"])
        [output] = (root/"certificates").iterdir()
        assert passed["verified"] == verify_file(output, required_role="control")
        assert passed["verified"]["strategies_checked"] == 540 and passed["non_pvm_settings"] == 2
        assert passed["original_inequivalence"]["settings"] == passed["repaired_inequivalence"]["settings"] == [0, 1]
        assert passed["repaired_inequivalence"]["nonzero_effects"] == [4, 5]
        assert passed["source_sha256"] == sha256(source.read_bytes()).hexdigest()
        assert passed["certificate_sha256"] == sha256(output.read_bytes()).hexdigest()
        # The same receipt writer persists the independently verified success path.
        receipt = root/"results"/"fixture-control-receipt.json"
        source_row, _, _ = load_checkpoint(source)
        assert certify_search.record_job(root, source_row, "control", output.name, receipt) == passed
        assert json.loads(receipt.read_bytes())["certificate"] == output.relative_to(root).as_posix()
        assert run(root) == ledger
        assert json.loads((root/"results"/"search_certification.json").read_text()) == ledger
        data = json.loads(source.read_bytes())
        data["summary"]["crossing"] = 0.1
        source.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError, match="changed after snapshot"):
            load_checkpoint(source, passed["source_sha256"])
        with pytest.raises(ValueError, match="inconsistent or non-finite crossing"):
            load_checkpoint(source)


def test_live_trigger_after_checkpoint_commit_resume_and_independent_batch_replay(monkeypatch):
    # Deliberately let a known infeasible dual past the floating separation
    # step. All subsequent arithmetic, receipts and batch replay are real.
    with TemporaryDirectory(dir=run_search.ROOT/"checkpoints") as directory:
        root = Path(directory)
        for name in ("checkpoints", "results", "certificates"):
            (root/name).mkdir()
        example = json.loads(write_fixture(root, "baddual", 2, 11/40).read_bytes())
        m = run_search.unpack(example["M"])
        scores = [-h for h in run_search.unpack(example["F"])]
        monkeypatch.setattr(run_search, "ROOT", root)
        monkeypatch.setattr(run_search, "make_seed", lambda *args: m)
        monkeypatch.setattr(run_search, "initial_witness", lambda *args: (scores, None))
        separate = run_search.separate
        monkeypatch.setattr(run_search, "separate",
                            lambda *a, **kw: replace(separate(*a, **kw), maximum=0.))
        args = SimpleNamespace(label="live", seed=1, iterations=0, enum_limit=20,
                               cap=24, rounds=1, response_steps=1)
        snapshots = []
        write = certify_search.atomic

        def observe(path, content):
            write(path, content)
            if path.name.startswith("certification-"):
                receipt = json.loads(path.read_bytes())
                source = root/"checkpoints"/receipt["checkpoint"]
                assert sha256(source.read_bytes()).hexdigest() == receipt["source_sha256"]
                snapshots.append(receipt)

        monkeypatch.setattr(certify_search, "atomic", observe)
        run_search.run_case("hesse9", args)
        live = snapshots[-1]
        assert live["status"] == "FAIL" and live["certificate"] is None
        assert len(live["attempts"]) == 3 and all("rejection" in t for t in live["attempts"])
        assert all(any(s["status"] == "RUNNING" and len(s["attempts"]) == i and
                       "rejection" not in s["attempts"][-1] for s in snapshots) for i in (1, 2, 3))
        assert not list((root/"certificates").iterdir())
        writes = len(snapshots)
        run_search.run_case("hesse9", args)
        assert len(snapshots) == writes
        # Simulate interruption after checkpoint commit but before a terminal receipt.
        receipt, = (root/"results").glob("certification-*.json")
        receipt.write_text(json.dumps(snapshots[1]), encoding="utf-8")
        run_search.run_case("hesse9", args)
        assert len(snapshots) > writes and snapshots[-1] == live
        assert certify_search.run(root)["jobs"] == [live]


def test_training_integral_and_nontrigger_round_do_not_start_exact_work(monkeypatch):
    from scripts import run_orbits

    with TemporaryDirectory(dir=run_search.ROOT/"checkpoints") as directory:
        root = Path(directory)
        for name in ("checkpoints", "results", "certificates"):
            (root/name).mkdir()
        orbit = root/"checkpoints"/"orbit_hesse.json"
        training = 0.4117101490499663
        original_entry = certify_search.certify_triggered_checkpoint

        def unexpected(*args, **kwargs):
            pytest.fail("nontrigger input entered the exact certification path")

        monkeypatch.setattr(certify_search, "certify_triggered_checkpoint", unexpected)
        monkeypatch.setattr(certify_search, "certify_candidate", unexpected)
        # Run the continuous-orbit producer, including its real checkpoint writer.
        # Only fitting and quadrature are stubbed to guarantee subthreshold estimates.
        monkeypatch.setattr(run_orbits, "ROOT", root)
        monkeypatch.setattr(run_orbits.sys, "argv", ["run_orbits.py"])
        monkeypatch.setattr(run_orbits, "quadrature", lambda *args: [0])
        monkeypatch.setattr(run_orbits, "fit_witness", lambda *args: (np.zeros(1), {}))
        monkeypatch.setattr(run_orbits, "orbit_ratio", lambda *args: training)
        monkeypatch.setattr(run_orbits, "optimal_effects", lambda *args: np.eye(3)[None, :, :])
        run_orbits.main()
        assert all(s["training"] == training for s in json.loads(orbit.read_bytes())["history"])
        with pytest.raises(ValueError, match="finite run_search checkpoint"):
            original_entry(orbit)
        finite = write_fixture(root/"checkpoints", "ordinary", 2, 0)
        obj = json.loads(finite.read_bytes())
        obj["summary"]["training"] = training
        finite.write_text(json.dumps(obj), encoding="utf-8")
        assert original_entry(finite) is None
        run_search.maybe_certify_finite(orbit, training)
        for value in (TRIGGER, 5/12-1e-4, float("inf"), float("-inf"), float("nan"),
                      obj["summary"]["crossing"]):
            run_search.maybe_certify_finite(finite, value)
        assert [p.name for p in (root/"results").iterdir()] == ["orbit_search.json"]
        ledger = certify_search.run(root)
        assert ledger["finite_candidates"] == 1 and ledger["advantage_triggered"] == 0
        assert ledger["jobs"] == [] and not list((root/"certificates").iterdir())
