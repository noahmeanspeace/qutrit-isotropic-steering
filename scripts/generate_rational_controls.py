"""From the project root run: python -m scripts.generate_rational_controls"""

import json
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from src.certify_rational import certify_candidate


def tetrahedral_control(settings):
    """Four nonorthogonal rank-one rays per setting, in distinct phase frames."""
    frames = ((0, 0, 0), (0, 1, 2), (0, 2, 1))
    if settings not in (2, 3):
        raise ValueError("this control uses two or three phase frames")
    units = ((1, 0), (0, 1), (-1, 0), (0, -1))
    measurements, witnesses = [], []
    for phases in frames[:settings]:
        effects, duals = [], []
        for s, t in product((1, -1), repeat=2):
            signs = (1, s, t)
            effect, witness = [], []
            for i in range(3):
                m_row, f_row = [], []
                for j in range(3):
                    re, im = units[(phases[i] - phases[j]) % 4]
                    re *= signs[i] * signs[j]
                    im *= signs[i] * signs[j]
                    m_row.append((Fraction(re, 4), Fraction(im, 4)))
                    offset = Fraction(7, 8) if i == j else 0
                    f_row.append((offset - Fraction(re, 3), Fraction(im, 3)))
                effect.append(m_row)
                witness.append(f_row)
            effects.append(effect)
            duals.append(witness)
        measurements.append(effects)
        witnesses.append(duals)
    return measurements, witnesses


def main():
    directory = ROOT / "certificates"
    directory.mkdir(exist_ok=True)
    for n, v in ((2, Fraction(9, 10)), (3, Fraction(7, 8))):
        m, f = tetrahedral_control(n)
        cert, report = certify_candidate(m, f, v, role="control")
        expected = n * (Fraction(7, 8) - (1 + 2*v) / 3)
        if (report.objective != expected or report.strategies != 4**n
                or any(report.povm_shifts) or report.witness_shift):
            raise ArithmeticError("fixed control did not reproduce its exact construction")
        path = directory / f"control_tetrahedral_{n}x4.json"
        out = NamedTemporaryFile("w", dir=directory, delete=False, suffix=".tmp",
                                 encoding="utf-8", newline="\n")
        tmp = Path(out.name)
        try:
            with out:
                json.dump(cert, out, separators=(",", ":"), allow_nan=False)
                out.write("\n")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        print(f"role=control file={path.name} v={v} strategies={report.strategies} "
              f"objective={report.objective}")


if __name__ == "__main__":
    main()
