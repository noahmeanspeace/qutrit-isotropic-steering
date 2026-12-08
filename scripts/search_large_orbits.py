"""Finite qutrit orbit score crossings. Floating-point diagnostics only.

Run python scripts/search_large_orbits.py from any directory. The checkpoint
producer is used to replay three seed fits. The finite-family scores and their
angular covering calculation are independent of its Haar integral estimates.
"""

import argparse
import hashlib
import json
import os
import sys
from itertools import permutations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path[:0] = [str(ROOT), str(ROOT / ".deps")]

import numpy as np


def adjoint(a):
    return a.conj().swapaxes(-2, -1)


def rotations(haar_seed):
    """216 projective Clifford representatives and 24 Haar draws x 9 Weyls."""
    j = np.arange(3)
    omega = np.exp(2j*np.pi/3)
    fourier = omega**np.outer(j, j) / np.sqrt(3)
    # Four mutually unbiased stabilizer bases. The subgroup stabilizing the
    # computational basis consists of 6 permutations x 9 diagonal phase gates.
    bases = [np.eye(3)] + [np.diag([1, 1, omega**k]) @ fourier for k in range(3)]
    clifford = np.array([base @ np.eye(3)[:, perm] @ np.diag([1, omega**a, omega**b])
                         for base in bases for perm in permutations(range(3))
                         for a in range(3) for b in range(3)])

    rng = np.random.Generator(np.random.PCG64(haar_seed))
    weyls = [np.roll(np.eye(3), a, axis=0) @ np.diag(omega**(b*j))
             for a in range(3) for b in range(3)]
    haar = []
    for _ in range(24):
        z = rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3))
        q, r = np.linalg.qr(z)
        q = q * (r.diagonal()/abs(r.diagonal()))
        haar.extend(w @ q for w in weyls)
    return {"clifford": clifford, "haar_weyl": np.array(haar)}


def finite_family(effects, fitted_scores, unitaries):
    """Rotate Alice effects; Bob's fitted scores rotate in the conjugate basis."""
    u = unitaries[:, None]
    measurements = u @ effects @ adjoint(u)
    scores = (u @ fitted_scores @ adjoint(u)).swapaxes(-2, -1) / len(u)
    traces = measurements.trace(axis1=-2, axis2=-1).real
    white = (traces * scores.trace(axis1=-2, axis2=-1).real).sum() / 9
    # tr(W M^T)/3 for the maximally entangled state.
    pure = np.einsum("xaij,xaij->", scores, measurements) / 3
    if abs(pure.imag) > 1e-10 or pure.real <= white:
        raise ValueError("quantum score needs a real, positive visibility slope")
    return scores, float(white), float(pure.real-white)


def midpoint_rays(nt, np_phase, block):
    """Stream a product grid on CP^2. The last phase index runs fastest."""
    shape = (nt, nt, np_phase, np_phase)
    total = nt**2 * np_phase**2
    theta = (np.arange(nt)+0.5) * (np.pi/(2*nt))
    phase = np.exp(2j*np.pi*(np.arange(np_phase)+0.5)/np_phase)
    for start in range(0, total, block):
        indices = np.arange(start, min(start+block, total))
        ia, ib, ip, iq = np.unravel_index(indices, shape)
        a, b = theta[ia], theta[ib]
        rays = np.column_stack((np.cos(a), np.sin(a)*np.cos(b)*phase[ip],
                                np.sin(a)*np.sin(b)*phase[iq]))
        yield start, rays


def grid_support(scores, nt, np_phase, block=256, *, save_strategy=False):
    if min(nt, np_phase, block) < 1:
        raise ValueError("grid counts and block size must be positive")
    m, k = scores.shape[:2]
    # Pack the Hermitian quadratic forms in 9 real coordinates, grouping
    # settings contiguously within an outcome for the blockwise reduction.
    upper = np.triu_indices(3, 1)
    off = scores[..., upper[0], upper[1]]
    packed = np.concatenate((scores.diagonal(axis1=-2, axis2=-1).real,
                             2*off.real, -2*off.imag), axis=-1)
    weights = np.ascontiguousarray(packed.transpose(2, 1, 0).reshape(9, k*m))
    best, best_index = -np.inf, None
    for start, rays in midpoint_rays(nt, np_phase, block):
        cross = rays[:, upper[0]].conj() * rays[:, upper[1]]
        coords = np.column_stack((abs(rays)**2, cross.real, cross.imag))
        overlaps = (coords @ weights).reshape(len(rays), k, m)
        # Each pure ray independently chooses the best outcome at each setting.
        values = overlaps.max(axis=1).sum(axis=1)
        i = int(np.argmax(values))
        if values[i] > best:
            best, best_index = float(values[i]), start+i

    eig = np.linalg.eigvalsh(scores)
    width = float((eig[..., -1]-eig[..., 0]).max(axis=1).sum())
    bins = np.array([nt, nt, np_phase, np_phase])
    indices = np.array(np.unravel_index(best_index, bins))
    a, b, p, q = (indices+0.5)*np.array([np.pi/2, np.pi/2, 2*np.pi, 2*np.pi])/bins
    z = np.array([np.cos(a), np.sin(a)*np.cos(b)*np.exp(1j*p),
                  np.sin(a)*np.sin(b)*np.exp(1j*q)])
    labels = np.einsum("i,xaij,j->xa", z.conj(), scores, z).real.argmax(axis=1)
    strategy_matrix = scores[np.arange(m), labels].sum(axis=0)
    direct = float(np.vdot(z, strategy_matrix@z).real)
    if abs(direct-best) > 1e-12 * (1+abs(best)):
        raise ArithmeticError("direct complex score disagrees with grid maximum")
    ht, hp = np.pi/(4*nt), np.pi/np_phase
    # Along the straight coordinate path, FS amplitude speed^2 <= 2 ht^2,
    # phase speed^2 = Var_p(0,dphi1,dphi2) <= hp^2. For the maximizing
    # strategy, the Rayleigh loss is <= spectral width * sin^2(distance).
    radius_sq = float(2*ht**2 + hp**2)
    margin = width * radius_sq
    result = {"grid_lower": best, "covered_upper": best+margin,
              "maximizing_grid_index": best_index, "spectral_width_sum": width,
              "fs_radius_squared_upper": radius_sq, "score_margin": margin,
              "grid_strategy_top_eigenvalue": float(np.linalg.eigvalsh(strategy_matrix)[-1])}
    if save_strategy:
        result["explicit_grid_point"] = {"angles": [a, b, p, q], "ray": matrices(z),
                                         "zero_based_labels": labels.tolist(),
                                         "rayleigh_score": direct}
    return result


def matrices(a):
    return {"real": a.real.tolist(), "imag": a.imag.tolist()}


def normalize_sdp_effects(raw):
    """Remove a small negative solver residual and enforce sum E = I by congruence."""
    smallest = float(np.linalg.eigvalsh(raw).min())
    if smallest < -1e-7 or np.linalg.norm(raw.sum(axis=0)-np.eye(3)) > 1e-7:
        raise ValueError("SDP replay has a material POVM residual")
    shift = max(0., -smallest) + 64*np.finfo(float).eps
    positive = (raw+adjoint(raw))/2 + shift*np.eye(3)
    vals, vecs = np.linalg.eigh(positive.sum(axis=0))
    invsqrt = (vecs / np.sqrt(vals)) @ vecs.conj().T
    normalized = invsqrt @ positive @ invsqrt
    return (normalized+adjoint(normalized))/2, shift


def replay(name, step, training):
    from scripts.run_orbits import seed_povm
    from src.orbit_search import fit_witness, optimal_effects, orbit_ratio, orthobasis

    path = ROOT / "checkpoints" / f"orbit_{name}.json"
    raw = path.read_bytes()
    cp = json.loads(raw)
    if cp["name"] != name:
        raise ValueError(f"checkpoint name mismatch in {path}")
    initial = seed_povm(name)
    effects, w = initial, None
    for i in range(step+1):
        if i:
            effects = optimal_effects(w, orbit_ratio(effects, w, training))
        w, _ = fit_witness(effects, training, w)
        row = cp["history"][i]
        traces = effects.trace(axis1=1, axis2=2).real
        training_value = orbit_ratio(effects, w, training)
        if (row["step"] != i or max(abs(traces-row["outcome_traces"])) > 2e-5
                or abs(training_value-row["training"]) > 2e-5):
            raise ValueError(f"checkpoint replay mismatch at {name}, step {i}")
    raw_effects = effects
    shift = 0.
    if step:
        effects, shift = normalize_sdp_effects(raw_effects)
    traces = effects.trace(axis1=1, axis2=2).real
    commutator = max(np.linalg.norm(p@q-q@p) for p in effects for q in effects)
    defect = max(np.linalg.norm(p@p-p) for p in effects)
    if min(traces) < 0.01 or commutator < 1e-4 or defect < 1e-3:
        raise ValueError(f"seed {name}, step {step} lost its four nonprojective outcomes")
    fitted = np.einsum("ab,bij->aij", w, orthobasis())
    meta = {"checkpoint": path.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": hashlib.sha256(raw).hexdigest(), "step": step,
            "checkpoint_training": row["training"], "replay_training": training_value,
            "checkpoint_heldout_mean": row["mean"], "outcome_traces": traces.tolist(),
            "replayed_min_eigenvalue": float(np.linalg.eigvalsh(raw_effects).min()),
            "sdp_identity_shift_before_congruence": shift,
            "max_effect_correction_frobenius": float(np.linalg.norm(effects-raw_effects, axis=(1, 2)).max()),
            "min_effect_eigenvalue": float(np.linalg.eigvalsh(effects).min()),
            "completeness_residual": float(np.linalg.norm(effects.sum(axis=0)-np.eye(3))),
            "max_idempotence_residual": float(defect), "max_commutator_norm": float(commutator),
            "initial_measurement": matrices(initial), "used_measurement": matrices(effects),
            "fitted_score_before_bob_transpose_and_normalization": matrices(fitted)}
    if step:
        meta["measurement_before_sdp_cleanup"] = matrices(raw_effects)
    return effects, fitted, meta


def hesse_control(training):
    from scripts.run_orbits import seed_povm
    from src.orbit_search import orbit_ratio, orthobasis, quadrature

    path = ROOT / "checkpoints" / "orbit_hesse.json"
    raw = path.read_bytes()
    cp = json.loads(raw)
    row = cp["history"][-1]
    if cp["name"] != "hesse" or row["step"] != 2:
        raise ValueError("expected final Hesse step 2 checkpoint")
    effects = np.array(cp["M_real"]) + 1j*np.array(cp["M_imag"])
    w = np.array(cp["w"])
    fitted = np.einsum("ab,bij->aij", w, orthobasis())
    heldout_seeds = [7888, 9911, 1326, 4552]
    training_value = orbit_ratio(effects, w, training)
    heldout = [orbit_ratio(effects, w, quadrature(11, i)) for i in heldout_seeds]
    if (abs(training_value-row["training"]) > 1e-10
            or max(abs(np.array(heldout)-row["heldout"])) > 1e-10):
        raise ValueError("stored Hesse M,W do not reproduce step 2 proxy scores")
    traces = effects.trace(axis1=1, axis2=2).real
    meta = {"checkpoint": path.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": hashlib.sha256(raw).hexdigest(), "step": 2,
            "label": "near-collapsed final Hesse negative control",
            "input_source": "stored final M_real, M_imag and w, all nine outcomes retained without repair or refit",
            "checkpoint_training": row["training"], "replay_training": training_value,
            "checkpoint_heldout_mean": row["mean"], "replay_heldout": heldout,
            "replay_heldout_mean": float(np.mean(heldout)),
            "heldout_quadrature": {"exponent": 11, "seeds": heldout_seeds},
            "outcome_traces": traces.tolist(),
            "outcome_indices_with_trace_below_1e-4": np.flatnonzero(traces < 1e-4).tolist(),
            "min_effect_eigenvalue": float(np.linalg.eigvalsh(effects).min()),
            "completeness_residual": float(np.linalg.norm(effects.sum(axis=0)-np.eye(3))),
            "initial_measurement": matrices(seed_povm("hesse")), "used_measurement": matrices(effects),
            "fitted_score_before_bob_transpose_and_normalization": matrices(fitted)}
    return effects, fitted, meta


def main(argv=None):
    from src.orbit_search import quadrature
    import clarabel
    import scipy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theta", type=int, default=16, help="bins per amplitude angle")
    parser.add_argument("--phase", type=int, default=56, help="bins per phase")
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--haar-seed", type=int, default=170031)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "large_orbits.json")
    args = parser.parse_args(argv)
    if min(args.theta, args.phase, args.block) <= 0:
        parser.error("grid counts and block must be positive")
    designs = rotations(args.haar_seed)
    training = quadrature(8, 302)
    report = {
        "status": "floating-point search diagnostic; no interval rounding or theorem",
        "reference_visibility": "5/12",
        "quantum_score": "white + v*slope; Alice M=U E U^dagger, Bob W=(U H U^dagger)^T/m",
        "lhs_support": "max_z sum_x max_a z^dagger W[x,a] z; covers all k^m strategies",
        "crossings": "(grid_lower-white)/slope and (covered_upper-white)/slope",
        "cover": "covered_upper = grid_lower + (2*h_theta^2+h_phase^2) * sum_x max_a spectral_width(W[x,a])",
        "grid": {"bins": [args.theta, args.theta, args.phase, args.phase],
                 "rays": args.theta**2 * args.phase**2, "block": args.block,
                 "h_theta": np.pi/(4*args.theta), "h_phase": np.pi/args.phase,
                 "coordinates": "(cos(alpha),sin(alpha)cos(beta)e^ip,sin(alpha)sin(beta)e^iq); cell midpoints, q fastest"},
        "rotation_designs": {
            "clifford": "216 projective Cliffords; four basis reps times six permutations times nine diagonal phase gates",
            "haar_weyl": "24 complex Ginibre QR draws with positive-diagonal R, each left-multiplied by nine Weyl gates",
            "pcg64_seed": args.haar_seed, "shared_across_seeds": True},
        "seed_replay": "scripts.run_orbits.seed_povm; quadrature(8,302); fit_witness at step 0; optimal_effects then fit_witness per later step",
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__,
                     "scipy": scipy.__version__, "clarabel": clarabel.__version__},
        "threads": 1, "seeds": {}, "families": []}
    for name, step in (("near_4_6431", 0), ("random_4_7183", 0), ("random_4_44", 1), ("hesse", 2)):
        control = name == "hesse"
        e, w, meta = hesse_control(training) if control else replay(name, step, training)
        report["seeds"][name] = meta
        for design in (("clifford",) if control else designs):
            u = designs[design]
            scores, white, slope = finite_family(e, w, u)
            result = grid_support(scores, args.theta, args.phase, args.block, save_strategy=control)
            result.update(seed=name, step=step, design=design, settings=len(u), outcomes=len(e),
                          strategy_count=str(len(e)**len(u)), white=white, slope=slope,
                          crossing_grid=(result["grid_lower"]-white)/slope,
                          crossing_explicit_strategy=(result["grid_strategy_top_eigenvalue"]-white)/slope,
                          crossing_covered=(result["covered_upper"]-white)/slope)
            if control:
                result["label"] = meta["label"]
                result["quantum_score_at_5_over_12"] = white + (5/12)*slope
                result["grid_score_excess_at_5_over_12"] = result["grid_lower"]-result["quantum_score_at_5_over_12"]
                result["training_proxy_below_but_finite_grid_above_5_over_12"] = (
                    meta["replay_training"] < 5/12 < result["crossing_grid"])
            report["families"].append(result)
            print(f"{name}@{step} {design} {len(u)} settings: "
                  f"{result['crossing_grid']:.9f} .. {result['crossing_covered']:.9f}", flush=True)
    for key in ("crossing_grid", "crossing_covered"):
        row = min(report["families"], key=lambda r: r[key])
        report["best_"+key] = {k: row[k] for k in ("seed", "design", key)}
    controls = sum("label" in row for row in report["families"])
    report["counts"] = {"seeds_including_control": len(report["seeds"]),
                        "primary_families": len(report["families"])-controls,
                        "negative_control_families": controls, "total_families": len(report["families"])}
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
