"""Exact standalone verifier for qutrit-steering-rational-v1.

Run `python src/independent_verifier.py` to check certificates/*.json, or pass
files, directories or glob patterns. Use --require-role advantage to enforce
the sub-5/12 claim. Each input produces a JSON log record on stdout. Exit 0
means every input passed, 1 means rejection, and 2 means missing input/usage.

In the |i,b> basis, rho = (1-v) I_9/9 + v sum_{i,j}|ii><jj|/3.
Tracing the Alice index of (M tensor I) rho therefore gives
sigma[b,c] = sum_{i,j} M[i,j] rho[3*j+b,3*i+c]. We construct rho and
perform that contraction on its entries. For an LHS assemblage each strategy
contributes tr((sum_x F[x,lambda[x]]) tau_lambda) >= 0 for tau_lambda PSD.
A strictly negative measured sum of traces thus certifies steering.
"""

import argparse
import glob
import json
import math
from fractions import Fraction
from itertools import product
from pathlib import Path


class VerificationError(ValueError):
    """Certificate violates the schema or an exact mathematical constraint."""


def _array(value, label, length=None):
    if not isinstance(value, list) or not value or (
        length is not None and len(value) != length
    ):
        size = "a nonempty array" if length is None else f"an array of length {length}"
        raise VerificationError(f"{label}: expected {size}")
    return value


def _rational(value, label):
    if not isinstance(value, str):
        raise VerificationError(f"{label}: expected a rational string")
    try:
        return Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise VerificationError(f"{label}: invalid rational {value!r}") from exc


def _read_matrix(rows, label):
    entries = []
    for i, row in enumerate(_array(rows, label, 3)):
        for j, entry in enumerate(_array(row, f"{label}[{i}]", 3)):
            loc = f"{label}[{i}][{j}]"
            real, imag = _array(entry, loc, 2)
            entries.append((_rational(real, loc), _rational(imag, loc)))
    for i in range(3):
        for j in range(i, 3):
            real, imag = entries[3*i+j]
            if entries[3*j+i] != (real, -imag):
                raise VerificationError(f"{label}: non-Hermitian at ({i},{j})")
    return entries


def _read_family(value, name):
    family = []
    scale = 1
    for x, setting in enumerate(_array(value, name)):
        loc = f"{name}[{x}]"
        matrices = []
        for a, rows in enumerate(_array(setting, loc)):
            matrix = _read_matrix(rows, f"{loc}[{a}]")
            for real, imag in matrix:
                scale = math.lcm(scale, real.denominator, imag.denominator)
            matrices.append(matrix)
        family.append(matrices)
    # One positive denominator per family. All subsequent matrix arithmetic
    # operates on Gaussian integers, even for singular or nearly singular PSDs.
    def scaled(matrix):
        return tuple((int(r * scale), int(i * scale)) for r, i in matrix)

    return [[scaled(m) for m in setting] for setting in family], scale


def _coordinates(matrix):
    """Nine additive integer coordinates of an already checked Hermitian 3x3."""
    return (matrix[0][0], matrix[4][0], matrix[8][0],
            *matrix[1], *matrix[2], *matrix[5])


def _check_psd(coords, kind, index):
    d0, d1, d2, r01, i01, r02, i02, r12, i12 = coords
    n01 = r01*r01 + i01*i01
    n02 = r02*r02 + i02*i02
    n12 = r12*r12 + i12*i12
    # Re(H01 H12 conjugate(H02)) is the real part of the three-cycle.
    cycle = (r01*r12 - i01*i12)*r02 + (r01*i12 + i01*r12)*i02
    minors = (d0, d1, d2, d0*d1 - n01, d0*d2 - n02, d1*d2 - n12,
              d0*d1*d2 + 2*cycle - d0*n12 - d1*n02 - d2*n01)
    for subset, value in zip(("0", "1", "2", "01", "02", "12", "012"), minors):
        if value < 0:
            raise VerificationError(
                f"{kind} {index}: principal minor [{subset}] has negative numerator {value}"
            )


def _density_matrix(v):
    """Return the real 9x9 numerator and its positive common denominator."""
    p, q = v.as_integer_ratio()
    rho = [[0]*9 for _ in range(9)]
    for k in range(9):
        rho[k][k] = q - p
    for i in range(3):
        for j in range(3):
            rho[3*i+i][3*j+j] += 3*p
    return rho, 9*q


def _partial_trace(effect, rho):
    sigma = []
    for b in range(3):
        for c in range(3):
            real = imag = 0
            for i in range(3):
                for j in range(3):
                    weight = rho[3*j+b][3*i+c]
                    r, s = effect[3*i+j]
                    real += r * weight
                    imag += s * weight
            sigma.append((real, imag))
    return sigma


def _score(measurements, witnesses, v, m_scale, f_scale):
    rho, rho_scale = _density_matrix(v)
    real = imag = 0
    for mx, fx in zip(measurements, witnesses):
        for effect, witness in zip(mx, fx):
            sigma = _partial_trace(effect, rho)
            for b in range(3):
                for c in range(3):
                    fr, fi = witness[3*b+c]
                    sr, si = sigma[3*c+b]
                    real += fr*sr - fi*si
                    imag += fr*si + fi*sr
    if imag:
        raise VerificationError("witness value is not real")
    return Fraction(real, m_scale * rho_scale * f_scale)


def verify_certificate(data, *, required_role=None):
    """Return exact audit results, or raise VerificationError on rejection.

    Only schema, model, role, v, M, F supply proof inputs. Producer metadata
    (including claimed strategies, scores, tolerances or counts) has no authority.
    """
    if not isinstance(data, dict) or data.get("schema") != "qutrit-steering-rational-v1":
        raise VerificationError("unsupported certificate schema")
    if data.get("model") != "isotropic":
        raise VerificationError("expected isotropic model")
    role = data.get("role")
    if role not in ("control", "advantage") or required_role not in (None, role):
        raise VerificationError(f"invalid or mismatched role {role!r} (required {required_role!r})")
    v = _rational(data.get("v"), "v")
    if not 0 <= v <= 1:
        raise VerificationError(f"visibility {v} outside [0,1]")
    if role == "advantage" and v >= Fraction(5, 12):
        raise VerificationError(f"advantage requires visibility strictly below 5/12, got {v}")

    measurements, m_scale = _read_family(data.get("M"), "M")
    witnesses, f_scale = _read_family(data.get("F"), "F")
    outcomes = [len(setting) for setting in measurements]
    if [len(setting) for setting in witnesses] != outcomes:
        raise VerificationError("M and F setting/outcome dimensions differ")
    identity = (m_scale, m_scale, m_scale, 0, 0, 0, 0, 0, 0)
    for x, mx in enumerate(measurements):
        coords = [_coordinates(m) for m in mx]
        for a, effect in enumerate(coords):
            _check_psd(effect, "M", (x, a))
        if tuple(map(sum, zip(*coords))) != identity:
            raise VerificationError(f"M[{x}]: effects do not sum to identity")

    f_coords = [[_coordinates(f) for f in fx] for fx in witnesses]
    checked = 0
    for strategy in product(*(range(n) for n in outcomes)):
        chosen = (fx[a] for fx, a in zip(f_coords, strategy))
        _check_psd(tuple(map(sum, zip(*chosen))), "strategy", strategy)
        checked += 1
    if checked != math.prod(outcomes):
        raise VerificationError("incomplete deterministic-strategy enumeration")
    score = _score(measurements, witnesses, v, m_scale, f_scale)
    if score >= 0:
        raise VerificationError(f"witness value {score} is not strictly negative")
    return {"model": "isotropic", "role": role, "v": str(v), "outcomes": outcomes,
            "strategies_checked": checked, "strategy_minors_checked": 7*checked,
            "effect_minors_checked": 7*sum(outcomes), "objective": str(score)}


def _unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise VerificationError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise VerificationError(f"invalid JSON constant {value}")


def verify_file(path, *, required_role=None):
    with Path(path).open(encoding="utf-8-sig") as stream:
        data = json.load(stream, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    return verify_certificate(data, required_role=required_role)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Verify exact qutrit steering certificates.")
    parser.add_argument("paths", nargs="*", help="JSON file, directory, or glob")
    parser.add_argument("--require-role", "--role", choices=("control", "advantage"))
    args = parser.parse_args(argv)
    default_dir = Path(__file__).resolve().parents[1] / "certificates"
    status = 0
    for spec in args.paths or [str(default_dir)]:
        path = Path(spec)
        if path.is_dir():
            files = sorted(path.glob("*.json"))
        elif path.is_file():
            files = [path]
        else:
            files = sorted(map(Path, glob.glob(spec)))
        if not files:
            print(json.dumps({"status": "NO_INPUT", "path": spec}))
            status = 2
        for file in files:
            try:
                result = verify_file(file, required_role=args.require_role)
            except (ValueError, OSError, RecursionError) as exc:
                record = {"status": "FAIL", "path": str(file), "error": str(exc)}
                status = max(1, status)
            else:
                record = {"status": "PASS", "path": str(file), **result}
            print(json.dumps(record))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
