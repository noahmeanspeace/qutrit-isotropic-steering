"""Run or resume finite-qutrit candidate searches, one native solver at a time."""
import argparse
from contextlib import contextmanager
import csv
from dataclasses import asdict
from fractions import Fraction
import hashlib
import io
from itertools import islice, product
import json
from math import isfinite
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / ".deps")]
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from src.seesaw_search import (child_commutator, crossing, initial_witness, make_seed, measurement_response,
                               optimize_bundle, optimize_witness, povm_residuals, score_line, separate)


CASES = {
    "extremal4": ("extremal4", 3),
    "projective3": ("projective3", 4),
    "projective5x3": ("projective3", 5),
    "split6x4": ("split_mub", 6),
    "mub8x3": ("mub_packs", 8),
    "hesse9": ("hesse9", 2),
    "orbit5": ("orbit5", 3),
    "cp2_design": ("cp2_design", 2),
    "split8x1": ("split_parent1", 8),
    "split8x2": ("split_parent2", 8),
    "mub8control": ("mub_packs", 8),
}

TRIGGER = Fraction(5, 12) - Fraction(1, 10_000)
FINITE_CHECKPOINT_PATTERN = "search-*.*.[0-9][0-9][0-9][0-9].json"


def below_certificate_trigger(value):
    return isfinite(value) and Fraction(str(value)) < TRIGGER


def maybe_certify_finite(path, value):
    if below_certificate_trigger(value) and path.match(FINITE_CHECKPOINT_PATTERN):
        from scripts.certify_search import certify_triggered_checkpoint
        job = certify_triggered_checkpoint(path)
        if job is not None:
            print(f"Exact certification {path.name}: {job['status']} "
                  f"({job.get('certificate') or job.get('error')})", flush=True)


def pack(groups):
    return [np.stack((g.real, g.imag), axis=-1).tolist() for g in groups]


def unpack(data):
    packed = [np.asarray(g) for g in data]
    return [g[..., 0] + 1j*g[..., 1] for g in packed]


def atomic(path, content):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


@contextmanager
def label_lock(label):
    """Let the OS release the writer lock even after interruption."""
    path = ROOT/"checkpoints"/f".search-{label}.lock"
    with path.open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"another search is writing label {label}") from exc
        yield


def encode(payload):
    return json.dumps(payload, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def summarize(label):
    rows = []
    for file in sorted((ROOT/"checkpoints").glob(f"search-{label}.*.json")):
        obj = json.loads(file.read_text(encoding="utf-8"))
        row = dict(obj["summary"], checkpoint=file.relative_to(ROOT).as_posix())
        rows.append(row)
    base = ROOT/"results"/f"search-{label}"
    mixed = [row for row in rows if row.get("min_split_commutator", 0) > 1e-9]
    resolved = [row for row in mixed if row["min_split_traceless_difference"]/row["slope"] >= 1e-4]
    atomic(base.with_suffix(".json"), json.dumps({
        "classification": "floating-point finite-family witness crossings",
        "limitations": [
            "Finite seeds and rank-one variational responses provide local search only.",
            "A capped exchange master may stop before convergence. Every retained witness undergoes full strategy separation.",
            "PSD feasibility and rounding guards are floating point. Independent certification is required.",
            "The CP2 seed is the uniform union of four MUBs, a randomized projective measurement.",
        ],
        "matrix_format": "Checkpoint M is Alice's POVM; F=-score is Bob's witness. Entries are [real,imag].",
        "best_noncommuting_split_measurement": min(mixed, key=lambda r:r["crossing"], default=None),
        "best_distinguished_noncommuting_split": min(resolved, key=lambda r:r["crossing"], default=None),
        "below_certificate_trigger": [r["checkpoint"] for r in rows if below_certificate_trigger(r["crossing"])],
        "rows": rows}, indent=2, allow_nan=False))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    atomic(base.with_suffix(".csv"), stream.getvalue())


def run_case(case, args):
    family, settings = CASES[case]
    config = dict(schema=2, family=family, settings=settings, seed=args.seed,
                  clarabel_tolerance=2e-8, scs_retry_tolerance=2e-6,
                  enum_limit=args.enum_limit, active_cap=args.cap, rounds=args.rounds,
                  response_steps=args.response_steps)
    mixed = family.startswith("split_parent")
    bundle = mixed or case == "mub8control"
    floors = {}
    parents = None
    if bundle:
        config.update(dual="spectral_bundle", planes=args.planes, radius=args.radius)
    if mixed:
        parents = make_seed("mub_packs", settings, args.seed)
        seed_groups = make_seed(family, settings, args.seed)
        floors = {x: 0.25*child_commutator(g) for x, g in enumerate(seed_groups) if len(g) == 4}
        config.update(naimark_amplitude=0.004,
                      initial_scores="inherited_unsplit_projectors")
        config["child_commutator_floors"] = {str(x):v for x, v in floors.items()}
        if args.split_signal:
            config["normalized_split_signal_floor"] = args.split_signal
    stem = f"search-{args.label}.{case}"
    directory = ROOT/"checkpoints"
    latest = sorted(directory.glob(stem+".*.json"))
    previous_schema = config["schema"]
    if latest:
        obj = json.loads(latest[-1].read_text(encoding="utf-8"))
        saved = dict(obj["config"])
        previous_schema = saved["schema"]
        if previous_schema == 1:
            # Same raw matrix convention. Schema 2 added an SCS retry and
            # a tighter spectral pruning bound without changing the objective.
            saved.update(schema=2, clarabel_tolerance=2e-8, scs_retry_tolerance=2e-6)
        if saved != config:
            raise ValueError("Resume configuration differs. Choose a distinct --label.")
        index = obj["summary"]["iteration"]+1
        groups = unpack(obj["M"])
        scores = [-g for g in unpack(obj["F"])]
        active = obj["active"]
        if abs(crossing(groups, scores)-obj["summary"]["crossing"]) > 1e-11:
            raise ValueError("checkpoint witness crossing mismatch")
        # Recover if interrupted between the durable snapshot and its receipt.
        maybe_certify_finite(latest[-1], obj["summary"]["crossing"])
    else:
        index = 0
        groups = make_seed(family, settings, args.seed)
        scores, _ = initial_witness(groups, args.enum_limit, parents)
        active = []
    for iteration in range(index, args.iterations+1):
        start = time.monotonic()
        before = crossing(groups, scores)
        info = {"before":before, "after":before, "masters":[]}
        delta = 0.0
        if iteration:
            if bundle:
                scores, active, info = optimize_bundle(groups, scores, active, enum_limit=args.enum_limit,
                    rounds=args.rounds, plane_cap=args.planes, radius=args.radius, min_split_signal=args.split_signal)
            else:
                scores, active, info = optimize_witness(
                    groups, scores, active, enum_limit=args.enum_limit, cap=args.cap, rounds=args.rounds)
            after = measurement_response(groups, scores, info["after"], steps=args.response_steps,
                                         child_floors=floors)
            delta = float(max(np.linalg.norm(h-g) for g, h in zip(groups, after)))
            groups = after
        oracle = separate(scores, enum_limit=args.enum_limit)
        residuals = povm_residuals(groups)
        white, slope = score_line(groups, scores)
        value = crossing(groups, scores)
        if (max(residuals["completeness"], residuals["hermiticity"], -residuals["minimum_eigenvalue"]) > 1e-9
                or oracle.maximum > oracle.guard or slope <= 0 or value > before+1e-10):
            raise ArithmeticError("POVM, witness, or monotonicity validation failed")
        row = dict(case=case, settings=settings, outcomes="x".join(str(len(g)) for g in groups),
                   iteration=iteration, crossing=value, before=before, after_dual=info["after"],
                   measurement_change=delta, white_score=white, slope=slope,
                   objective_F_at_5_over_12=-(white+5/12*slope),
                   worst_strategy_score=oracle.maximum, strategy_guard=oracle.guard,
                   strategies=oracle.total, leaf_evaluations=oracle.evaluated,
                   pruned_strategies=oracle.pruned, method=oracle.method,
                   active_cones=0 if bundle else len(active), master_solves=len(info["masters"]),
                   last_master_status=info["masters"][-1]["status"] if iteration else "seed",
                   min_outcome_trace=float(min(np.trace(g, axis1=1, axis2=2).real.min() for g in groups)),
                   score_settings=sum(int(np.linalg.norm(g-g[-1])>1e-8) for g in scores),
                   elapsed_s=time.monotonic()-start)
        if mixed:
            differences = [scores[x][0]-scores[x][1] for x in floors]
            averaged = [g.copy() for g in scores]
            for x in floors:
                averaged[x][:2] = averaged[x][:2].mean(axis=0)
            ablation = separate(averaged, enum_limit=args.enum_limit)
            avg_white, avg_slope = score_line(groups, averaged)
            row.update(min_split_commutator=min(child_commutator(groups[x]) for x in floors),
                       min_split_witness_difference=float(min(np.linalg.norm(d) for d in differences)),
                       min_split_traceless_difference=float(min(np.linalg.norm(d-d.trace()*np.eye(3)/3)
                                                                for d in differences)),
                       min_split_effect_gram_singular=float(min(np.linalg.svd(groups[x].reshape(4, 9),
                                                        compute_uv=False)[-1] for x in floors)),
                       averaged_children_crossing=(ablation.maximum+ablation.guard-avg_white)/avg_slope,
                       spectral_planes=max((e["planes"] for e in info["masters"]), default=0))
        path = directory/f"{stem}.{iteration:04d}.json"
        atomic(path, encode(dict(config=config, previous_schema=previous_schema, summary=row, measurement_residuals=residuals,
                                 separation=asdict(oracle), dual_step=info, active=active,
                                 M=pack(groups), F=pack([-s for s in scores]))))
        maybe_certify_finite(path, value)
        summarize(args.label)
        previous_schema = config["schema"]
        print(f"{case} step {iteration}: v={value:.12f} ({oracle.evaluated}+{oracle.pruned}"
              f"={oracle.total}), change={delta:.4g}, {row['elapsed_s']:.2f}s", flush=True)
    # Recover aggregate files after a crash between a durable checkpoint and summary write.
    summarize(args.label)


def handoff():
    """Select on persisted raw snapshots, then independently enumerate in certificate sign convention."""
    import mpmath as mp
    from src.assemblages import direct_trace
    candidates = {}
    for path in sorted((ROOT/"checkpoints").glob("search-*.*.*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))["summary"]
        keys = ["overall"]
        if row["case"] == "mub8control":
            keys.append("eight_projective_settings_same_optimizer")
        if row.get("min_split_commutator", 0) > 1e-9:
            keys.append("noncommuting_split_measurements")
            if row["min_split_traceless_difference"]/row["slope"] >= 1e-4:
                keys.append("outcome_distinguishing_witness")
                if row["outcomes"].split("x").count("4") >= 2:
                    keys.append("at_least_two_outcome_distinguishing_splits")
                if row["averaged_children_crossing"] > row["crossing"]+1e-7:
                    keys.append("better_than_averaged_children")
        for key in keys:
            if key not in candidates or row["crossing"] < candidates[key][0]:
                candidates[key] = row["crossing"], path
    checks = {}
    for _, path in sorted(set(candidates.values())):
        raw = path.read_bytes()
        obj = json.loads(raw)
        row = obj["summary"]
        m, f = unpack(obj["M"]), unpack(obj["F"])
        def exhaustive(witness):
            stream = product(*(range(len(g)) for g in witness))
            minimum, n, worst = np.inf, 0, ()
            while batch := list(islice(stream, 64)):
                ids = np.asarray(batch)
                vals = np.linalg.eigvalsh(sum(g[ids[:, x]] for x, g in enumerate(witness)))[:, 0]
                j = np.argmin(vals)
                if vals[j] < minimum:
                    minimum, worst = float(vals[j]), batch[j]
                n += len(ids)
            return minimum, n, worst
        minimum, n, worst = exhaustive(f)
        with mp.workdps(60):
            mat = sum((mp.matrix(g[i].tolist()) for g, i in zip(f, worst)), mp.zeros(3))
            precise = mp.nstr(mp.eighe(mat, eigvals_only=True)[0], 35)
        def objective(v, witness=f):
            return sum(np.trace(w@direct_trace(e, v)).real for group, ws in zip(m, witness)
                       for e, w in zip(group, ws))
        zero, pure = objective(0), objective(1)
        value = zero/(zero-pure)
        if n != row["strategies"] or abs(value-row["crossing"]) > 2e-12 or minimum < -1e-11:
            raise ArithmeticError(f"independent raw matrix audit failed for {path.name}")
        checks[path.name] = dict(checkpoint=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(raw).hexdigest(),
                                 all_strategies_enumerated=n, min_strategy_F_eigenvalue=minimum,
                                 worst_strategy=worst, worst_eigenvalue_60_digit_recheck=precise,
                                 direct_partial_trace_crossing=value, objective_F_at_5_over_12=objective(5/12),
                                 summary=row)
        if "averaged_children_crossing" in row:
            merged = [g.copy() for g in f]
            for g in merged:
                if len(g) == 4:
                    g[:2] = g[:2].mean(axis=0)
            shift, _, _ = exhaustive(merged)
            zero, pure = objective(0, merged), objective(1, merged)
            averaged = (zero-shift)/(zero-pure)
            if abs(averaged-row["averaged_children_crossing"]) > 2e-11:
                raise ArithmeticError("independent averaged-child crossing mismatch")
            checks[path.name].update(averaged_children_exhaustive_crossing=averaged,
                                     averaging_penalty=averaged-value)
    report = dict(kind="Floating-point leads for C. No rational or interval certificate.",
                  trigger="crossing < 5/12 - 0.0001",
                  triggered=any(below_certificate_trigger(value) for value, _ in candidates.values()),
                  selection={k:p.name for k, (_, p) in candidates.items()}, audits=checks)
    atomic(ROOT/"results"/"search-handoff.json", json.dumps(report, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*CASES, "all"], default="all")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2512)
    parser.add_argument("--label", default="finite")
    parser.add_argument("--enum-limit", type=int, default=96)
    parser.add_argument("--cap", type=int, default=112)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--response-steps", type=int, default=12)
    parser.add_argument("--planes", type=int, default=1024)
    parser.add_argument("--radius", type=float, default=0.012)
    parser.add_argument("--split-signal", type=float, default=0.,
                        help="Optional normalized child-score difference along the child projector difference")
    parser.add_argument("--handoff-only", action="store_true",
                        help="Audit the best saved candidates across labels and update search-handoff.json")
    args = parser.parse_args()
    if args.handoff_only:
        handoff()
        return
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", args.label):
        parser.error("label must contain 1-60 letters, digits, underscores or hyphens")
    if not (0 <= args.iterations <= 9999 and args.seed >= 0 and 4 <= args.cap <= 256
            and 0 <= args.enum_limit <= 256 and args.rounds >= 1 and args.response_steps >= 1
            and 32 <= args.planes <= 4096 and 0 < args.radius < 1 and 0 <= args.split_signal < 1):
        parser.error("invalid budgets (at most 256 active cones and enumeration limit 256)")
    with label_lock(args.label):
        for case in CASES if args.case == "all" else [args.case]:
            run_case(case, args)


if __name__ == "__main__":
    main()
