"""Certify one snapshot of run_search checkpoints. Run from the project root:

    python -m scripts.certify_search

All labels and iterations participate. Rerunning refreshes the same two
search-control slots. Each eligible advantage has a checkpoint-specific slot.
The live search writes results/certification-<checkpoint stem>.json for each
triggered checkpoint. The batch independently replays the same trials.
"""

from fractions import Fraction
from hashlib import sha256
from itertools import combinations, combinations_with_replacement
import json
from math import floor, isfinite, prod
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from scripts.run_search import (FINITE_CHECKPOINT_PATTERN as PATTERN, TRIGGER, atomic,
                                below_certificate_trigger, crossing, encode, unpack)
from src.certify_rational import certify_candidate
from src.independent_verifier import verify_file

import numpy as np


BASELINE = Fraction(5, 12)


def nonprojective_evidence(settings, *, original, pair=None):
    """Find a pair inequivalent even under conjugation and outcome permutation.

    Effect traces and real Hilbert-Schmidt products are invariants under both
    unitary and antiunitary conjugation. Unequal sorted multisets suffice.
    Coincident invariants leave the pair unresolved. Raw checkpoint floats are
    read as exact binary rationals with a 1e-9 separation guard. Repaired
    rational matrices need no guard. Setting indices are zero-based.
    """
    guard = Fraction(1, 10**9) if original else 0
    traces = [[sum(Fraction(h[i][i][0]) for i in range(3)) for h in group]
              for group in settings]
    counts = [sum(t > guard for t in group) for group in traces]
    active = [i for i, count in enumerate(counts) if count > 3]
    overlaps = {}

    def gram(x):
        if x not in overlaps:
            vectors = [[Fraction(z) for row in h for entry in row for z in entry]
                       for h in settings[x]]
            overlaps[x] = [sum(a*b for a, b in zip(p, q))
                           for p, q in combinations_with_replacement(vectors, 2)]
        return overlaps[x]

    def difference(first, second):
        size = max(len(first), len(second))
        # Allow arbitrary permutations including padded zero outcomes.
        left = sorted([*first, *([0]*(size-len(first)))])
        right = sorted([*second, *([0]*(size-len(second)))])
        index = max(range(size), key=lambda k: abs(left[k] - right[k]))
        gap = abs(left[index] - right[index])
        if gap > guard:
            return dict(sorted_index=index, values=[str(left[index]), str(right[index])],
                        absolute_gap=str(gap))

    pairs = combinations(active, 2) if pair is None else [pair]
    for x, y in pairs:
        if x not in active or y not in active:
            continue
        invariant = "effect_traces"
        witness = difference(traces[x], traces[y])
        if witness is None:
            invariant = "real_hilbert_schmidt_products"
            witness = difference(gram(x), gram(y))
        if witness:
            return len(active), dict(settings=[x, y], nonzero_effects=[counts[x], counts[y]],
                                     invariant=invariant, **witness)
    return len(active), None


def load_checkpoint(path, expected_digest=None):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("checkpoint changed after snapshot; rerun for the new bytes")
    obj = json.loads(raw)
    meta = obj["summary"]
    if path.name.rsplit(".", 3)[1:3] != [meta["case"], f"{meta['iteration']:04d}"]:
        raise ValueError("checkpoint name disagrees with its case or iteration")
    m, f = unpack(obj["M"]), unpack(obj["F"])
    sizes = list(map(len, m))
    if not sizes or sizes != list(map(len, f)) or 0 in sizes:
        raise ValueError("invalid setting/outcome counts")
    for family in (obj["M"], obj["F"]):
        for k, group in zip(sizes, family):
            array = np.asarray(group)
            if array.shape != (k, 3, 3, 2) or not np.isfinite(array).all():
                raise ValueError("expected finite 3x3 [real,imag] matrices")
    if (meta["settings"] != len(m) or meta["strategies"] != prod(sizes)
            or meta["outcomes"] != "x".join(map(str, sizes))):
        raise ValueError("checkpoint dimensions disagree with summary")
    value = meta["crossing"]
    replay = crossing(m, [-h for h in f])
    if not isfinite(value) or not isfinite(replay) or abs(value - replay) > 1e-11:
        raise ValueError(f"inconsistent or non-finite crossing: saved={value}, replay={replay}")
    non_pvm, pair = nonprojective_evidence(obj["M"], original=True)
    row = dict(checkpoint=path.name, sha256=digest, case=meta["case"],
               iteration=meta["iteration"], crossing=value, outcomes=sizes,
               non_pvm_settings=non_pvm, original_inequivalence=pair)
    return row, m, f


def select_jobs(rows):
    """Return all strictly triggered cases and at most two other controls."""
    jobs, controls = [], []
    for row in sorted(rows, key=lambda r: (r["crossing"], r["checkpoint"])):
        value = Fraction(str(row["crossing"]))
        if below_certificate_trigger(value):
            stem = Path(row["checkpoint"]).stem
            jobs.append((row, "advantage", f"advantage_{stem}.json"))
        elif value < 1:
            controls.append(row)
    best_eight = next((r for r in controls if r["outcomes"] == [3]*8), None)
    non_pvm = next((r for r in controls if len(r["outcomes"]) >= 5
                    and r["original_inequivalence"] is not None), None)
    if best_eight:
        jobs.append((best_eight, "control", "control_search_8x3.json"))
    if non_pvm:
        jobs.append((non_pvm, "control", "control_search_nonprojective.json"))
    return jobs


def trial_parameters(value, role):
    value = max(Fraction(0), Fraction(str(value)))
    near = min(Fraction(1), Fraction(floor(value*1000) + 1, 1000))
    if role == "advantage":
        if value >= TRIGGER:
            raise ValueError("crossing outside strict advantage trigger")
        if near >= BASELINE:
            # The trigger guarantees >1e-4 of room. Choose a short interior decimal.
            near = Fraction(floor((value+BASELINE)*50_000), 100_000)
        last = BASELINE - Fraction(1, 10**10)
    else:
        last = min(Fraction(1), near + Fraction(1, 1000))
    return ((near, 10**8), (near, 10**11), (last, 10**13))


def publish(path, cert, role, report):
    """Check the serialized file with D's verifier before replacing its slot."""
    pending = NamedTemporaryFile("w", encoding="utf-8", newline="\n", suffix=".tmp",
                                 dir=path.parent, delete=False)
    tmp = Path(pending.name)
    try:
        with pending:
            pending.write(encode(cert) + "\n")
        audit = verify_file(tmp, required_role=role)
        if (Fraction(audit["objective"]) != report.objective
                or audit["strategies_checked"] != report.strategies):
            raise ArithmeticError("producer and independent verifier disagree")
        digest = sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return audit, digest


def certify_job(root, row, role, name, attempts, persist=lambda: None):
    _, m, f = load_checkpoint(root/"checkpoints"/row["checkpoint"], row["sha256"])
    for v, grid in trial_parameters(row["crossing"], role):
        trial = dict(v=str(v), grid=grid)
        attempts.append(trial)
        persist()
        try:
            cert, report = certify_candidate(m, f, v, role=role, grid=grid)
        except ValueError as exc:
            trial["rejection"] = str(exc)
            persist()
            continue
        raw_pair = row["original_inequivalence"]
        non_pvm, pair = nonprojective_evidence(cert["M"], original=False,
                                              pair=raw_pair["settings"] if raw_pair else None)
        if name == "control_search_nonprojective.json" and not (raw_pair and pair and len(m) >= 5):
            trial["rejection"] = "same original pair lacks a nonprojectivity or inequivalence witness after repair"
            persist()
            continue
        path = root/"certificates"/name
        audit, digest = publish(path, cert, role, report)
        return dict(status="PASS", certificate=path.relative_to(root).as_posix(),
                    certificate_sha256=digest, verified=audit, non_pvm_settings=non_pvm,
                    original_inequivalence=raw_pair, repaired_inequivalence=pair,
                    witness_shift=str(report.witness_shift),
                    povm_shifts=[str(s) for s in report.povm_shifts])
    raise ValueError("all exact certification trials rejected; see attempts")


def record_job(root, row, role, name, receipt=None):
    job = dict(checkpoint=row["checkpoint"], source_sha256=row["sha256"],
               crossing=row["crossing"], role=role, attempts=[], status="RUNNING", certificate=None)

    def persist():
        if receipt is not None:
            atomic(receipt, json.dumps(job, indent=2, allow_nan=False) + "\n")

    persist()
    try:
        job.update(certify_job(root, row, role, name, job["attempts"], persist))
    except (ValueError, ArithmeticError, OSError) as exc:
        job.update(status="FAIL", error=str(exc))
    persist()
    return job


def certify_triggered_checkpoint(path):
    """Recompute a single persisted finite crossing; skip completed live work on resume."""
    if path.parent.name != "checkpoints" or not path.match(PATTERN):
        raise ValueError("expected a finite run_search checkpoint")
    row, _, _ = load_checkpoint(path)
    if not below_certificate_trigger(row["crossing"]):
        return None
    root = path.parent.parent
    name = f"advantage_{path.stem}.json"
    receipt = root/"results"/f"certification-{path.stem}.json"
    if receipt.exists():
        previous = json.loads(receipt.read_bytes())
        if previous.get("source_sha256") == row["sha256"]:
            if (previous["status"] == "FAIL" and previous["attempts"]
                    and all("rejection" in t for t in previous["attempts"])):
                return previous
            certificate = root/"certificates"/name
            if (previous["status"] == "PASS" and certificate.is_file()
                    and sha256(certificate.read_bytes()).hexdigest() == previous["certificate_sha256"]):
                return previous
    return record_job(root, row, "advantage", name, receipt)


def run(root=ROOT):
    entries, errors, jobs = [], [], []
    paths = sorted((root/"checkpoints").glob(PATTERN))
    for path in paths:
        try:
            row, _, _ = load_checkpoint(path)
            entries.append(row)
        except (OSError, ValueError, TypeError, IndexError, KeyError) as exc:
            errors.append(dict(checkpoint=path.name, error=str(exc)))
    for row, role, name in select_jobs(entries):
        jobs.append(record_job(root, row, role, name))
    counts = {role: sum(j["role"] == role and j["status"] == "PASS" for j in jobs)
              for role in ("control", "advantage")}
    best = min(entries, key=lambda r: (r["crossing"], r["checkpoint"]), default=None)
    ledger = dict(scope="finite isotropic run_search checkpoint snapshot",
                  pattern=PATTERN, trigger_strictly_below=str(TRIGGER),
                  floating_global_best=best,
                  nonprojective_control_rule=("at least five total settings; same pair with >3 "
                      "nonzero effects and unequal invariant multisets before and after repair; "
                      "original trace and gap guard 1e-9; zero-based setting indices"),
                  checkpoint_count=len(paths), finite_candidates=len(entries),
                  advantage_triggered=sum(j["role"] == "advantage" for j in jobs),
                  verified_counts=counts, input_errors=errors, jobs=jobs, inputs=entries)
    atomic(root/"results"/"search_certification.json",
           json.dumps(ledger, indent=2, ensure_ascii=True, allow_nan=False) + "\n")
    return ledger


if __name__ == "__main__":
    result = run()
    for job in result["jobs"]:
        print(job["role"], job["checkpoint"], job["status"], job.get("verified", job.get("error")))
    print("snapshot", result["checkpoint_count"], "triggered", result["advantage_triggered"],
          "verified", result["verified_counts"], "input errors", len(result["input_errors"]))
    sys.exit(int(bool(result["input_errors"] or any(j["status"] != "PASS" for j in result["jobs"]))))
