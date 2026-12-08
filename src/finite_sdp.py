"""Full finite LHS primal in real Hermitian coordinates, with native Clarabel."""
from itertools import product

import clarabel
import numpy as np
from scipy import sparse
from .assemblages import assemblage


def hermitian_basis():
    basis = list(np.diag(row).astype(complex) for row in np.eye(3))
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        for z in (1, 1j):
            h = np.zeros((3, 3), dtype=complex)
            h[i, j], h[j, i] = z, np.conj(z)
            basis.append(h)
    return np.array(basis)


def coords(matrix):
    return np.array([*matrix.diagonal().real,
                     *[y for z in matrix[np.triu_indices(3, 1)] for y in (z.real,z.imag)]])


def cone_coords(h):
    real = np.block([[h.real, -h.imag], [h.imag, h.real]])
    return [real[i,j]*(1 if i == j else np.sqrt(2)) for j in range(6) for i in range(j+1)]


def solve_finite(settings, model="isotropic", cap=1000, report_almost=False):
    """Use sum_lambda H_lambda=I/3 and omit only redundant last outcomes."""
    import math
    sizes = tuple(map(len, settings))
    if math.prod(sizes) > cap:
        raise ValueError("strategy count exceeds configured full-primal budget")
    choices = np.array(list(product(*map(range, sizes))))
    n = len(choices)
    rows = [np.ones(n)]
    b0 = [coords(np.eye(3)/3)]
    slope = [np.zeros(9)]
    for x, group in enumerate(settings):
        for a, e in enumerate(group[:-1]):
            rows.append(choices[:, x] == a)
            zero = coords(assemblage(e, 0, model))
            b0.append(zero)
            slope.append(coords(assemblage(e, 1, model))-zero)
    b = np.concatenate(b0)
    eq = sparse.hstack([sparse.kron(sparse.csc_matrix(rows), sparse.eye(9)), -np.concatenate(slope)[:,None]])
    basis = hermitian_basis()
    packing = sparse.csc_matrix(np.array([cone_coords(h) for h in basis]).T)
    psd = sparse.hstack([-sparse.kron(sparse.eye(n), packing), sparse.csc_matrix((21*n, 1))])
    # Restrict 0 <= v <= 1, including families compatible at the physical endpoint.
    bounds = sparse.hstack([sparse.csc_matrix((2,9*n)), np.array([[1.],[-1.]])])
    a_matrix = sparse.vstack([eq, psd, bounds],format="csc")
    rhs = np.r_[b, np.zeros(21*n), 1., 0.]
    cost = np.r_[np.zeros(9*n), -1.]
    cones = [clarabel.ZeroConeT(len(b)), *[clarabel.PSDTriangleConeT(6) for _ in range(n)],
             clarabel.NonnegativeConeT(2)]
    options = clarabel.DefaultSettings()
    options.verbose = False
    options.max_threads = 1
    options.chordal_decomposition_enable = False
    options.tol_gap_abs = options.tol_gap_rel = options.tol_feas = 2e-10
    engine = clarabel.DefaultSolver(sparse.csc_matrix((len(cost),len(cost))), cost, a_matrix,
                                    rhs, cones, options)
    sol = engine.solve()
    if str(sol.status) != "Solved" and not (report_almost and str(sol.status)=="AlmostSolved"):
        raise RuntimeError(f"Clarabel status {sol.status}")
    h = np.tensordot(np.asarray(sol.x[:-1]).reshape(n,9), basis, axes=1)
    v = float(sol.x[-1])
    residual = max(np.linalg.norm(h[choices[:,x] == a].sum(axis=0) - assemblage(e,v,model))
                   for x, group in enumerate(settings) for a,e in enumerate(group))
    return dict(model=model, solver="Clarabel", status=str(sol.status), strategies=n,
                visibility=v, primal_value=-sol.obj_val, dual_value=-sol.obj_val_dual,
                gap=abs(sol.obj_val-sol.obj_val_dual), primal_residual=sol.r_prim,
                dual_residual=sol.r_dual, iterations=sol.iterations,
                min_hidden_eigenvalue=float(np.linalg.eigvalsh(h).min()),
                marginal_max_frobenius=float(residual), solve_s=sol.solve_time)

