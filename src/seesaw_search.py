"""Finite isotropic qutrit search. All spectral bounds here are floating point.

Bob scores S=-F have LHS bound max_lambda lambda_max(sum S[x,lambda[x]]).
Shifting every score by -bound*I/m gives the certificate sign convention F.
The exchange SDP uses sum S = sum H[x,a] - Y, H[x,last]=0. It minimizes
Tr(Y)/3 - sum Tr(H sigma(0)) subject to sum Tr(H (sigma(1)-sigma(0)))=1.
Missing cones can only influence the proposed scores. The oracle evaluates
every proposal before it competes with the incumbent.
"""
from dataclasses import dataclass
from heapq import heappush, heapreplace
from itertools import islice, product
from math import prod

import numpy as np
from scipy import sparse
from scipy.linalg import expm

from .assemblages import assemblage, mub_effects
from .finite_sdp import cone_coords, hermitian_basis


def _adj(a):
    return a.conj().swapaxes(-2, -1)


def _herm(a):
    return (a + _adj(a)) / 2


def _polar_rows(v):
    u, _, vh = np.linalg.svd(v, full_matrices=False)
    return u @ vh


def _effects(v):
    return np.einsum("ia,ja->aij", v, v.conj())


def _frame(effects):
    vals, vecs = np.linalg.eigh(effects)
    if np.max(np.abs(vals[:, :-1])) > 1e-8:
        raise ValueError("rank-one measurement response requires rank-one input")
    return (vecs[:, :, -1] * np.sqrt(np.maximum(vals[:, -1:], 0))).T


def _gaussian(rng, shape):
    return rng.normal(size=shape) + 1j*rng.normal(size=shape)


def _hesse():
    w = np.exp(2j*np.pi/3)
    return np.array([np.roll([0, 1, -w**q], p)
                     for p in range(3) for q in range(3)]).T / np.sqrt(2)


def make_seed(family, settings, seed):
    """Return independently oriented extremal frames or exact design seeds."""
    if settings < 2:
        raise ValueError("at least two settings required")
    if family in ("split_parent1", "split_parent2"):
        if family == "split_parent2" and settings < 6:
            raise ValueError("the second split is at setting index 5")
        groups = make_seed("mub_packs", settings, seed)
        rng = np.random.default_rng(np.random.SeedSequence([seed, 192]))
        for x in (1,) if family == "split_parent1" else (1, 5):
            base = _frame(groups[x])
            frame = base[:, [0, 0, 1, 2]].copy()
            frame[:, :2] /= np.sqrt(2)
            z = _gaussian(rng, (4, 4))
            frame = frame @ expm(0.004*(z-_adj(z)))
            groups[x] = _effects(frame)
        return groups
    rng = np.random.default_rng(seed)
    mubs = [_frame(e) for e in mub_effects()]
    groups = []
    for x in range(settings):
        rot = _polar_rows(_gaussian(rng, (3, 3)))
        if family == "projective3":
            v = rot
        elif family == "mub_packs":
            if x % 4 == 0:
                orientation = np.eye(3) if x == 0 else rot
            v = orientation @ mubs[x % 4]
        elif family == "extremal4":
            v = _polar_rows(_gaussian(rng, (3, 4)))
        elif family == "hesse9":
            v = rot @ _hesse() / np.sqrt(3)
        elif family == "orbit5":
            indices = rng.choice(9, size=5, replace=False)
            v = rot @ _polar_rows(_hesse()[:, indices])
        elif family == "split_mub":
            base = mubs[x % 4] if x < 4 else rot
            v = base[:, [0, 0, 1, 2]].copy()
            v[:, :2] /= np.sqrt(2)
            z = _gaussian(rng, (4, 4))
            v = v @ expm(0.055*(z-_adj(z)))
        elif family == "cp2_design":
            # Uniform complete MUB union is a projective 2-design in CP^2.
            v = rot @ np.column_stack(mubs) / 2
        else:
            raise ValueError(f"unknown seed family {family}")
        groups.append(_effects(v))
    return groups


def povm_residuals(groups):
    return {
        "completeness": float(max(np.linalg.norm(g.sum(axis=0)-np.eye(3)) for g in groups)),
        "hermiticity": float(max(np.max(np.abs(g-_adj(g))) for g in groups)),
        "minimum_eigenvalue": float(min(np.linalg.eigvalsh(g).min() for g in groups)),
    }


@dataclass
class Separation:
    maximum: float
    guard: float
    choices: list
    evaluated: int
    pruned: int
    total: int
    method: str


def separate(scores, *, enum_limit=96, keep=1, batch=32):
    """Top-k separation. DFS workspace is bounded independently of strategy count.

    For remaining groups B_x, U_x=mean(B_x)+lambda_max(B_x[a]-mean(B_x))_max I
    dominates every choice. Weyl's inequality bounds an entire prefix subtree.
    Enumerate short suffixes in batches. Add a scale-aware rounding allowance
    before pruning. This allowance is a numerical precaution, not interval math.
    """
    groups = [np.asarray(g) for g in scores]
    sizes = tuple(len(g) for g in groups)
    if not sizes or min(sizes) < 1 or keep < 1 or batch < 1 or enum_limit < 0:
        raise ValueError("invalid oracle dimensions or budgets")
    total = prod(sizes)
    suffix = [prod(sizes[x:]) for x in range(len(groups)+1)]
    tails = [np.zeros((3, 3), complex) for _ in suffix]
    radii = [0.0 for _ in suffix]
    scale = 1.0
    for x in reversed(range(len(groups))):
        group = groups[x]
        if group.shape != (sizes[x], 3, 3) or not np.isfinite(group).all():
            raise ValueError("nonfinite or malformed score matrix")
        if np.max(np.abs(group-_adj(group))) > 1e-10:
            raise ValueError("oracle requires Hermitian scores")
        center = group.mean(axis=0)
        combos = group-center
        radius = np.linalg.eigvalsh(combos).max()+radii[x+1]
        # Joint Loewner upper bounds for short blocks are tighter than adding
        # individual radii. All choices in each short block are included.
        for y in range(x+1, len(groups)):
            if len(combos)*sizes[y] > 96:
                break
            dev = groups[y]-groups[y].mean(axis=0)
            combos = (combos[:, None]+dev[None, :]).reshape(-1, 3, 3)
            radius = min(radius, np.linalg.eigvalsh(combos).max()+radii[y+1])
        radii[x] = radius
        tails[x] = tails[x+1]+center+(radius-radii[x+1])*np.eye(3)
        scale += np.linalg.norm(group, axis=(1, 2)).max()
    guard = float(64*np.finfo(float).eps*(1+len(groups))*scale)
    heap = []
    evaluated = 0
    pruned = 0

    def leaves(prefix, partial, depth):
        nonlocal evaluated
        stream = product(*(range(k) for k in sizes[depth:]))
        while rows := list(islice(stream, batch)):
            choices = np.asarray(rows, dtype=int)
            matrices = np.repeat(partial[None], len(rows), axis=0)
            for j, group in enumerate(groups[depth:]):
                matrices += group[choices[:, j]]
            vals = np.linalg.eigvalsh(matrices)[:, -1]
            for i in np.argsort(vals)[-keep:]:
                entry = float(vals[i]), prefix+rows[i]
                if len(heap) < keep:
                    heappush(heap, entry)
                elif entry > heap[0]:
                    heapreplace(heap, entry)
            evaluated += len(rows)

    def visit(depth, prefix, partial):
        nonlocal pruned
        if len(heap) == keep and np.linalg.eigvalsh(partial+tails[depth])[-1]+guard < heap[0][0]:
            pruned += suffix[depth]
            return
        if suffix[depth] <= batch:
            leaves(prefix, partial, depth)
            return
        children = partial + groups[depth]
        ranking = np.linalg.eigvalsh(children+tails[depth+1])[:, -1]
        for a in np.argsort(-ranking):
            visit(depth+1, prefix+(int(a),), children[a])

    zero = np.zeros((3, 3), complex)
    if total <= enum_limit:
        leaves((), zero, 0)
        method = "enumeration"
    else:
        visit(0, (), zero)
        method = "branch_and_bound"
    if evaluated + pruned != total:
        raise ArithmeticError("incomplete strategy coverage")
    ordered = sorted(heap, reverse=True)
    return Separation(ordered[0][0], guard, [c for _, c in ordered], evaluated, pruned, total, method)


def score_line(groups, scores):
    """Pure and white trace contractions evaluated separately to expose the slope."""
    white = sum(np.dot(np.trace(g, axis1=1, axis2=2).real,
                       np.trace(s, axis1=1, axis2=2).real) for g, s in zip(groups, scores))/9
    pure = sum(np.einsum("aij,aij->", g, s).real for g, s in zip(groups, scores))/3
    return float(white), float(pure-white)


def _feasible(scores, oracle):
    shift = (oracle.maximum+oracle.guard)*np.eye(3)/len(scores)
    return [s-shift for s in scores]


def crossing(groups, scores):
    white, slope = score_line(groups, scores)
    return -white/slope if slope > 1e-12 else float("inf")


def initial_witness(groups, enum_limit, parents=None):
    scores = []
    for x, g in enumerate(groups):
        if parents is not None:
            p = parents[x]
            idx = [0, 0, 1, 2] if len(g) == 4 else range(3)
            scores.append(p[idx].transpose(0, 2, 1))
            continue
        weights = np.trace(g, axis1=1, axis2=2).real
        scores.append(g.transpose(0, 2, 1)/np.maximum(weights[:, None, None], 1e-14))
    oracle = separate(scores, enum_limit=enum_limit)
    return _feasible(scores, oracle), oracle


def _dual_problem(groups, active, reference, box):
    """Native Clarabel SDP over 9 real coordinates for each free H and Y."""
    import clarabel
    from .finite_sdp import coords
    basis = hermitian_basis()
    widths = [len(g)-1 for g in groups]
    starts = np.cumsum([1, *widths])
    blocks = int(starts[-1])
    slope = np.zeros((blocks, 9))
    cost = np.zeros((blocks, 9))
    cost[0, :3] = 1/3
    ref = [-sum(g[-1] for g in reference)]
    for x, (g, r) in enumerate(zip(groups, reference)):
        for a, e in enumerate(g[:-1]):
            white = assemblage(e, 0)
            delta = assemblage(e, 1)-white
            slope[starts[x]+a] = np.einsum("bij,ji->b", basis, delta).real
            cost[starts[x]+a] = -np.einsum("bij,ji->b", basis, white).real
            ref.append(r[a]-r[-1])
    signs = sparse.lil_matrix((len(active), blocks))
    signs[:, 0] = -1
    for i, row in enumerate(active):
        for x, a in enumerate(row):
            if a < widths[x]:
                signs[i, starts[x]+a] = 1
    pack = sparse.csc_matrix(np.asarray([cone_coords(h) for h in basis]).T)
    a_rows = [sparse.csc_matrix(slope.reshape(1, -1)), sparse.kron(signs.tocsc(), pack)]
    rhs = [np.ones(1), np.zeros(21*len(active))]
    cones = [clarabel.ZeroConeT(1), *[clarabel.PSDTriangleConeT(6) for _ in active]]
    if box is not None:
        norm = score_line(groups, reference)[1]
        center = np.concatenate([coords(h) for h in ref])/norm
        identity = sparse.eye(9*blocks)
        a_rows.extend([identity, -identity])
        rhs.extend([center+box, box-center])
        cones.append(clarabel.NonnegativeConeT(18*blocks))
    opts = clarabel.DefaultSettings()
    opts.verbose = False
    opts.max_threads = 1
    opts.chordal_decomposition_enable = False
    opts.tol_gap_abs = opts.tol_gap_rel = opts.tol_feas = 2e-8
    dim = 9*blocks
    sol = clarabel.DefaultSolver(sparse.csc_matrix((dim, dim)), cost.ravel(),
                                 sparse.vstack(a_rows, format="csc"), np.concatenate(rhs), cones, opts).solve()
    status = str(sol.status)
    vector = sol.x
    if status != "Solved":
        # Lower-triangular column packing for SCS, upper for Clarabel.
        # Pair symmetry gives a fixed row permutation inside each real PSD cone.
        import scs
        upper = [(i, j) for j in range(6) for i in range(j+1)]
        perm = [upper.index((j, i)) for j in range(6) for i in range(j, 6)]
        cone_rows = (21*np.arange(len(active))[:, None]+np.array(perm)).ravel()
        rows = [a_rows[0], *a_rows[2:], a_rows[1].tocsr()[cone_rows]]
        b = np.concatenate([rhs[0], *rhs[2:], rhs[1][cone_rows]])
        data = dict(A=sparse.vstack(rows, format="csc"), b=b, c=cost.ravel())
        cone = dict(z=1, l=18*blocks if box is not None else 0, s=[6]*len(active))
        retry = scs.solve(data, cone, eps_abs=2e-6, eps_rel=2e-6, max_iters=7000, verbose=False)
        status += " -> SCS " + retry["info"]["status"]
        if retry["info"]["status_val"] != 1:
            return None, status
        vector = retry["x"]
    mats = np.asarray(vector).reshape(blocks, 9) @ basis.reshape(9, 9)
    mats = mats.reshape(blocks, 3, 3)
    scores = [np.concatenate([mats[starts[x]:starts[x+1]], np.zeros((1, 3, 3))])-mats[0]/len(groups)
              for x in range(len(groups))]
    return scores, status


def optimize_witness(groups, incumbent, active=(), *, enum_limit=96, cap=112, rounds=8):
    """Exchange PSD cones. A local coordinate box stabilizes incomplete masters."""
    if cap < 4 or rounds < 1:
        raise ValueError("need at least four active slots and one master round")
    sizes = tuple(map(len, groups))
    count = prod(sizes)
    full = count <= min(enum_limit, cap)
    best = incumbent
    before = best_value = crossing(groups, best)
    if full:
        pool = set(product(*(range(k) for k in sizes)))
    else:
        # Preserve difficult constraints across outer iterations, leaving room for new cuts.
        pool = set(tuple(row) for row in active[:cap//3])
        pool.update(separate(best, enum_limit=enum_limit, keep=min(12, cap//3)).choices)
    log = []
    for i in range(1 if full else rounds):
        if len(pool) == count:
            full = True
        proposal, status = _dual_problem(groups, sorted(pool), incumbent,
                                         None if full else 0.18/max(1, len(groups)/3))
        entry = dict(status=status, active=len(pool), full_master=full)
        log.append(entry)
        if proposal is None:
            break
        oracle = separate(proposal, enum_limit=enum_limit, keep=1 if full else min(16, cap))
        feasible = _feasible(proposal, oracle)
        value = crossing(groups, feasible)
        entry.update(max_violation=oracle.maximum, repaired_crossing=value,
                     evaluated=oracle.evaluated, pruned=oracle.pruned)
        if value < best_value:
            best, best_value = feasible, value
        if full or oracle.maximum <= 1e-8 or len(pool) >= cap:
            break
        new = [row for row in oracle.choices if row not in pool][:cap-len(pool)]
        if not new:
            break
        pool.update(new)
    # An interior point on the segment often retains the useful transverse
    # part of a late cut proposal with a smaller global feasibility repair.
    if not full and proposal is not None:
        slope = score_line(groups, incumbent)[1]
        for fraction in (0.5, 0.2, 0.07):
            trial = [(1-fraction)*r/slope + fraction*s for r, s in zip(incumbent, proposal)]
            trial = _feasible(trial, separate(trial, enum_limit=enum_limit))
            value = crossing(groups, trial)
            if value < best_value:
                best, best_value = trial, value
    return best, sorted(pool), dict(before=before, after=best_value, masters=log)


def child_commutator(g):
    return float(np.linalg.norm(g[0]@g[1]-g[1]@g[0]))


def optimize_bundle(groups, incumbent, active=(), *, enum_limit=96, rounds=12,
                    plane_cap=1024, radius=0.012, min_split_signal=0.0):
    """Kelley LP in a box with spectral separation; extract only rank-one planes.

    For slope-normalized reference S write S'=S+dH, with slope(dH)=0.
    Minimize t-white(S') with <u|sum S'[x,a_x]|u> <= t. Every separated
    full-strategy objective supplies a feasible upper crossing after shifting.
    The optimization box, finite planes and stopping budget limit sharpness.
    """
    from scipy.optimize import linprog
    if rounds < 1 or plane_cap < 32 or radius <= 0:
        raise ValueError("invalid bundle budget")
    basis = hermitian_basis()
    offsets = np.cumsum([0, *map(len, groups)])
    n = 9*int(offsets[-1])
    normalization = score_line(groups, incumbent)[1]
    ref = [s/normalization for s in incumbent]
    white = np.concatenate([np.einsum("bij,aji->ab", basis,
                           np.array([assemblage(e, 0) for e in g])).real.ravel() for g in groups])
    slope = np.concatenate([np.einsum("bij,aji->ab", basis, np.array(
        [assemblage(e, 1)-assemblage(e, 0) for e in g])).real.ravel() for g in groups])
    cost = np.r_[-white, 1.]
    best = incumbent
    start_value = best_value = crossing(groups, incumbent)
    plane_rows = []
    plane_rhs = []
    recent = []
    logs = []
    signal_rows = []
    signal_rhs = []
    split_directions = {}
    if min_split_signal:
        for x, g in enumerate(groups):
            if len(g) != 4:
                continue
            p = [e.T/e.trace().real for e in g[:2]]
            direction = _herm(p[0]-p[1])
            direction -= np.eye(3)*direction.trace()/3
            direction /= np.linalg.norm(direction)
            split_directions[x] = direction
            coeff = np.einsum("bij,ji->b", basis, direction).real
            row = np.zeros(n+1)
            i = 9*offsets[x]
            row[i:i+9], row[i+9:i+18] = -coeff, coeff
            signal_rows.append(row)
            signal_rhs.append(np.trace(direction @ (ref[x][0]-ref[x][1])).real-min_split_signal)

    def admissible(scores):
        return all(np.trace(d @ (scores[x][0]-scores[x][1])).real >= min_split_signal-2e-7
                   for x, d in split_directions.items())

    def cut(scores, choices):
        ids = np.asarray(choices)
        count = len(ids)
        sums = sum(g[ids[:, x]] for x, g in enumerate(scores))
        ref_sums = sum(g[ids[:, x]] for x, g in enumerate(ref))
        vectors = np.linalg.eigh(sums)[1][:, :, -1]
        coeff = np.einsum("ki,bij,kj->kb", vectors.conj(), basis, vectors).real
        loc = ((ids + offsets[:-1])*9)[:, :, None]+np.arange(9)
        cols = np.column_stack([loc.reshape(count, -1), np.full(count, n)])
        vals = np.column_stack([np.tile(coeff, (1, len(groups))), -np.ones(count)])
        row = np.repeat(np.arange(count), cols.shape[1])
        plane_rows.append(sparse.csr_matrix((vals.ravel(), (row, cols.ravel())), shape=(count, n+1)))
        plane_rhs.append(-np.einsum("ki,kij,kj->k", vectors.conj(), ref_sums, vectors).real)

    per_round = min(64, max(8, plane_cap//(rounds+2)))
    initial = separate(ref, enum_limit=enum_limit, keep=per_round)
    first = list(dict.fromkeys(initial.choices+[tuple(r) for r in active[:per_round]]))
    cut(ref, first[:plane_cap])
    for i in range(rounds):
        planes = sum(map(len, plane_rhs))
        width = radius * (1. if i < rounds//2 or best_value < start_value-1e-7 else 0.35)
        rows, rhs = plane_rows, plane_rhs
        if signal_rows:
            rows = [*rows, sparse.csr_matrix(signal_rows)]
            rhs = [*rhs, signal_rhs]
        result = linprog(cost, A_ub=sparse.vstack(rows), b_ub=np.concatenate(rhs),
                         A_eq=np.r_[slope, 0.][None, :], b_eq=[0.],
                         bounds=[(-width, width)]*n+[(None, None)], method="highs-ds")
        log = dict(status=f"HiGHS {result.status}", planes=planes, radius=width)
        logs.append(log)
        if not result.success:
            break
        delta = (result.x[:-1].reshape(-1, 9) @ basis.reshape(9, 9)).reshape(-1, 3, 3)
        trial = [g+delta[offsets[x]:offsets[x+1]] for x, g in enumerate(ref)]
        oracle = separate(trial, enum_limit=enum_limit, keep=per_round)
        repaired = _feasible(trial, oracle)
        value = crossing(groups, repaired)
        log.update(repaired_crossing=value, max_violation=oracle.maximum-result.x[-1],
                   evaluated=oracle.evaluated, pruned=oracle.pruned)
        if value < best_value and admissible(repaired):
            best_value, best = value, repaired
        recent = oracle.choices
        if oracle.maximum <= result.x[-1]+2e-8 or planes >= plane_cap:
            break
        cut(trial, recent[:plane_cap-planes])
    # Probe the ray from the true feasible incumbent even when the final
    # master endpoint overshot a nearby spectral face.
    if logs and result.success:
        for f in (0.35, 0.1, 0.025):
            middle = [(1-f)*g+f*h for g, h in zip(ref, trial)]
            middle = _feasible(middle, separate(middle, enum_limit=enum_limit))
            value = crossing(groups, middle)
            if value < best_value and admissible(middle):
                best_value, best = value, middle
    return best, recent, dict(before=start_value, after=best_value, masters=logs)


def measurement_response(groups, scores, visibility, steps=12, child_floors=None):
    """Retracted gradient ascent on 3-by-k row isometries, setting by setting."""
    result = []
    for x, (group, s) in enumerate(zip(groups, scores)):
        operators = (visibility/3*s.transpose(0, 2, 1) +
                     (1-visibility)/9*np.trace(s, axis1=1, axis2=2)[:, None, None]*np.eye(3))
        operators = operators - operators.mean(axis=0)
        v = _frame(group)
        scale = np.max(np.linalg.norm(operators, axis=(1, 2)))
        if scale < 1e-14:
            result.append(group.copy())
            continue
        operators = operators/scale
        for _ in range(steps):
            gv = np.einsum("aij,ja->ia", operators, v)
            tangent = gv - _herm(gv@_adj(v))@v
            squared = np.vdot(tangent, tangent).real
            if squared < 1e-18:
                break
            old = np.vdot(v, gv).real
            for step in (1., 0.5, 0.25, 0.125, 0.0625):
                trial = _polar_rows(v + step*tangent)
                if child_floors and x in child_floors and child_commutator(_effects(trial)) < child_floors[x]:
                    continue
                value = np.einsum("ia,aij,ja->", trial.conj(), operators, trial).real
                if value >= old+1e-4*step*squared:
                    v = trial
                    break
            else:
                break
        result.append(_effects(v))
    if crossing(result, scores) > crossing(groups, scores):
        return [g.copy() for g in groups]
    return result
