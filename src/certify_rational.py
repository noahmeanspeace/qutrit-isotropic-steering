"""Repair finite qutrit POVMs and certify isotropic steering over Q(i).

certify_candidate(M, F, v, role=...) returns (v1 JSON dictionary, report).
M and F are indexed [setting][outcome][row][column]. Entries may be
complex numbers or (real, imaginary) pairs. Exact rational components are
preserved. Each floating component is rounded to the nearest grid tick.
"""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import lcm, prod
from numbers import Complex, Integral, Rational, Real


# Packed Hermitian matrix: 3 diagonals, then (Re, Im) of H01, H02, H12.
_IDENTITY = (1, 1, 1, 0, 0, 0, 0, 0, 0)
_UPPER = ((0, 1), (0, 2), (1, 2))


@dataclass(frozen=True)
class RepairReport:
    objective: Fraction
    strategies: int
    # Shifts in original units, after affine centering and before rescaling.
    povm_shifts: tuple[Fraction, ...]
    # Added to every outcome of setting zero only.
    witness_shift: Fraction


def _exact_real(value):
    if isinstance(value, Rational):
        # NumPy integer components must leave fixed-width arithmetic.
        return Fraction(int(value.numerator), int(value.denominator))
    return Fraction(value)


def _real(value, grid):
    if isinstance(value, (Rational, str)):
        return _exact_real(value)
    if isinstance(value, Real) and hasattr(value, "as_integer_ratio"):
        try:
            exact = Fraction(*value.as_integer_ratio())
        except (ValueError, OverflowError) as exc:
            raise ValueError("candidate contains a non-finite number") from exc
        return Fraction(round(exact * grid), grid)
    raise ValueError(f"expected a real or rational component, got {type(value).__name__}")


def _complex_parts(value, grid):
    if isinstance(value, (Real, str)):
        return _real(value, grid), 0
    if isinstance(value, Complex):
        return _real(value.real, grid), _real(value.imag, grid)
    try:
        real, imag = value
    except (TypeError, ValueError) as exc:
        raise ValueError("expected a number or [real, imag] pair") from exc
    return _real(real, grid), _real(imag, grid)


def _hermitian(matrix, grid):
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("expected 3 by 3 matrices")
    entries = [[_complex_parts(z, grid) for z in row] for row in matrix]
    packed = [entries[i][i][0] for i in range(3)]
    for i, j in _UPPER:
        r, s = entries[i][j]
        t, u = entries[j][i]
        packed.extend(((r + t) / 2, Fraction(s - u, 2)))
    return tuple(packed)


def _integer_blocks(matrices):
    scale = lcm(*(x.denominator for h in matrices for x in h))
    return [tuple(x.numerator * (scale // x.denominator) for x in h)
            for h in matrices], scale


def _shift(h, t):
    return (h[0] + t, h[1] + t, h[2] + t, *h[3:])


def _psd(h):
    """All seven principal minors of a Hermitian integer 3 by 3 matrix."""
    a, b, c, x, y, u, v, z, w = h
    if min(a, b, c) < 0:
        return False
    p, q, r = x*x + y*y, u*u + v*v, z*z + w*w
    if a*b < p or a*c < q or b*c < r:
        return False
    triple = (x*z - y*w)*u + (x*w + y*z)*v
    return a*b*c + 2*triple >= a*r + b*q + c*p


def _required_shift(h, current):
    """Smallest integer >= current for which h + tI is PSD."""
    if _psd(_shift(h, current)):
        return current
    lo = current
    hi = max(1, 2 * lo)
    while not _psd(_shift(h, hi)):
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _psd(_shift(h, mid)):
            hi = mid
        else:
            lo = mid
    return hi


def _repair_povm(setting, grid):
    matrices, scale = _integer_blocks(setting)
    # Integer-lattice shifts can be made as fine as the requested float grid
    # even when the rounded entries happen to have small denominators.
    scale_grid = lcm(scale, grid)
    factor = scale_grid // scale
    count = len(matrices)
    total = tuple(map(sum, zip(*matrices)))
    residual = tuple(i * scale - s for i, s in zip(_IDENTITY, total))
    centered = [tuple((count*x + e)*factor for x, e in zip(h, residual))
                for h in matrices]
    shift = 0
    for h in centered:
        shift = _required_shift(h, shift)
    blocks = [_shift(h, shift) for h in centered]
    denominator = count * (scale_grid + shift)
    if (tuple(map(sum, zip(*blocks))) != tuple(i * denominator for i in _IDENTITY)
            or not all(_psd(h) for h in blocks)):
        raise ArithmeticError("exact POVM repair failed")
    return blocks, denominator, Fraction(shift, count * scale_grid)


def _strategy_sums(settings):
    for selected in product(*settings):
        yield tuple(map(sum, zip(*selected)))


def _dual_blocks(settings, grid):
    flat, scale = _integer_blocks([h for setting in settings for h in setting])
    denominator = lcm(scale, grid)
    factor = denominator // scale
    blocks = iter(tuple(x * factor for x in h) for h in flat)
    dual = [[next(blocks) for _ in setting] for setting in settings]
    shift = 0
    count = 0
    for h in _strategy_sums(dual):
        shift = _required_shift(h, shift)
        count += 1
    if count != prod(map(len, dual)):
        raise ArithmeticError("incomplete deterministic strategy enumeration")
    if shift:
        dual[0] = [_shift(h, shift) for h in dual[0]]
        if not all(_psd(h) for h in _strategy_sums(dual)):
            raise ArithmeticError("exact deterministic strategy repair failed")
    return dual, denominator, Fraction(shift, denominator), count


def _objective(measurements, dual, dual_scale, visibility):
    result = Fraction(0)
    for (setting, m_scale), witnesses in zip(measurements, dual):
        overlap = trace_product = 0
        for m, f in zip(setting, witnesses):
            # tr(F M^T): the two imaginary parts enter with a minus sign.
            overlap += sum(m[i]*f[i] for i in range(3))
            overlap += 2*sum(m[i]*f[i] - m[i+1]*f[i+1] for i in (3, 5, 7))
            trace_product += sum(m[:3]) * sum(f[:3])
        result += (3*visibility*overlap + (1-visibility)*trace_product) / (
            9 * m_scale * dual_scale)
    return result


def _json_matrix(h, scale):
    def pair(real, imag=0):
        return [str(Fraction(real, scale)), str(Fraction(imag, scale))]

    matrix = [[None] * 3 for _ in range(3)]
    for i in range(3):
        matrix[i][i] = pair(h[i])
    for k, (i, j) in enumerate(_UPPER):
        real, imag = h[3 + 2*k:5 + 2*k]
        matrix[i][j] = pair(real, imag)
        matrix[j][i] = pair(real, -imag)
    return matrix


def certify_candidate(M, F, v, *, role, grid=10**8):
    """Return a certificate only for a strictly negative exact objective.

    v is an exact rational string, integer or Fraction in [0,1]. The
    'advantage' role also requires v < 5/12. Each setting may have a
    different positive outcome count, shared between M and F. grid bounds
    rounding of float components by 1/(2*grid) before Hermitian projection.
    Runtime scales with the product of the outcome counts. Strategy sums
    are streamed and all decisions after rounding use exact arithmetic.
    """
    if role not in ("control", "advantage"):
        raise ValueError("role must be control or advantage")
    if not isinstance(v, (str, Rational)):
        raise ValueError("supply v as an exact rational")
    visibility = _exact_real(v)
    if not 0 <= visibility <= 1:
        raise ValueError("visibility must be in [0,1]")
    if role == "advantage" and visibility >= Fraction(5, 12):
        raise ValueError("advantage requires v < 5/12")
    if not isinstance(grid, Integral) or isinstance(grid, bool) or grid <= 0:
        raise ValueError("grid must be a positive integer")
    grid = int(grid)
    if not len(M) or len(M) != len(F):
        raise ValueError("M and F must have matching nonempty settings")
    measurements, shifts, witnesses = [], [], []
    for m, f in zip(M, F):
        if not len(m) or len(m) != len(f):
            raise ValueError("M and F must have matching nonempty outcomes")
        blocks, scale, shift = _repair_povm([_hermitian(h, grid) for h in m], grid)
        measurements.append((blocks, scale))
        shifts.append(shift)
        witnesses.append([_hermitian(h, grid) for h in f])
    dual, dual_scale, shift, count = _dual_blocks(witnesses, grid)
    objective = _objective(measurements, dual, dual_scale, visibility)
    if objective >= 0:
        raise ValueError(f"repaired objective {objective} must be strictly negative")
    certificate = {
        "schema": "qutrit-steering-rational-v1",
        "model": "isotropic",
        "role": role,
        "v": str(visibility),
        "M": [[_json_matrix(h, scale) for h in setting] for setting, scale in measurements],
        "F": [[_json_matrix(h, dual_scale) for h in setting] for setting in dual],
    }
    return certificate, RepairReport(objective, count, tuple(shifts), shift)
