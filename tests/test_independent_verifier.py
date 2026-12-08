"""Independent exact fixtures; runnable with unittest or pytest."""

import json
import subprocess
import sys
import unittest
from fractions import Fraction as Q
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from src import independent_verifier as verifier


def diagonal(*values):
    return [[[str(values[i] if i == j else 0), "0"] for j in range(3)]
            for i in range(3)]


def control():
    # Alice measures Z and Y on a qubit, and tosses a fair coin on level 2.
    # Bob uses 7I_2/8 - P_a^T on that qubit and zero on level 2.
    mz, my, fz, fy = [], [], [], []
    for a in (0, 1):
        mz.append(diagonal(1-a, a, "1/2"))
        fz.append(diagonal(Q(7, 8)-(1-a), Q(7, 8)-a, 0))
        m = diagonal("1/2", "1/2", "1/2")
        f = diagonal("3/8", "3/8", 0)
        imag = Q(2*a-1, 2)
        for matrix in (m, f):
            matrix[0][1][1] = str(imag)
            matrix[1][0][1] = str(-imag)
        my.append(m)
        fy.append(f)
    return {"schema": "qutrit-steering-rational-v1", "model": "isotropic",
            "role": "control", "v": "1", "M": [mz, my], "F": [fz, fy]}


class VerifierTests(unittest.TestCase):
    def reject(self, data, message):
        with self.assertRaisesRegex(verifier.VerificationError, message):
            verifier.verify_certificate(data)

    def test_genuine_complex_witness_unequal_outcomes(self):
        data = control()
        self.assertEqual(verifier.verify_certificate(data)["objective"], "-1/6")
        # Split one effect in half twice; the associated dual term stays the same.
        effect = data["M"][1].pop()
        half = [[[str(Q(k)/2) for k in z] for z in row] for row in effect]
        data["M"][1].extend([half, half])
        data["F"][1].append(data["F"][1][-1])
        result = verifier.verify_certificate(data)
        self.assertEqual(result["objective"], "-1/6")
        self.assertEqual(result["outcomes"], [2, 3])
        self.assertEqual(result["strategies_checked"], 6)
        self.assertEqual(result["strategy_minors_checked"], 42)
        self.assertEqual(result["effect_minors_checked"], 35)

    def test_omission_of_any_single_strategy(self):
        strategies = list(product(range(2), range(3)))
        for omitted in strategies:
            with self.subTest(omitted=omitted):
                data = control()
                data.update(v="0", M=[], F=[], strategies_checked=5, objective="-2",
                            strategies=[s for s in strategies if s != omitted])
                for n, selected in zip((2, 3), omitted):
                    # The assemblage always returns selected. Its score is -2.
                    # All listed strategy sums are 0 or 2I; the omitted one is -2I.
                    data["M"].append([diagonal(*([int(a == selected)]*3)) for a in range(n)])
                    data["F"].append([diagonal(*([-1 if a == selected else 1]*3))
                                      for a in range(n)])
                with self.assertRaises(verifier.VerificationError) as caught:
                    verifier.verify_certificate(data)
                self.assertIn(f"strategy {omitted}: principal minor [0]", str(caught.exception))

    def test_exact_score_boundary_and_wrong_sign(self):
        data = control()
        data.update(v="3/4", objective="-999")
        self.reject(data, "value 0 is not strictly negative")
        epsilon = Q(1, 10**60)
        data["v"] = str(Q(3, 4) + epsilon)
        self.assertEqual(Q(verifier.verify_certificate(data)["objective"]), -2*epsilon/3)
        data["v"] = str(Q(3, 4) - epsilon)
        self.reject(data, "not strictly negative")
        data = control()
        for f in data["F"][1]:
            f[0][1], f[1][0] = f[1][0], f[0][1]
        self.reject(data, "value 1/2 is not strictly negative")
        data = control()
        for fx in data["F"]:
            for f in fx:
                for row in f:
                    for z in row:
                        z[:] = [str(-Q(t)) for t in z]
        self.reject(data, "strategy .*negative")

    def test_original_partial_trace_vs_closed_form_entrywise(self):
        m = ((2, 0), (3, 1), (-2, 4), (3, -1), (5, 0),
             (1, -2), (-2, -4), (1, 2), (7, 0))
        for v in (Q(0), Q(1), Q(27, 83)):
            rho, d = verifier._density_matrix(v)
            self.assertEqual(sum(rho[k][k] for k in range(9)), d)
            sigma = verifier._partial_trace(m, rho)
            for b, c in product(range(3), repeat=2):
                r, i = m[3*c+b]
                noise = (1-v)*14/9 if b == c else 0
                sr, si = sigma[3*b+c]
                self.assertEqual((Q(sr, d), Q(si, d)), (v*r/3+noise, v*i/3))
            identity = tuple((int(b == c), 0) for b, c in product(range(3), repeat=2))
            marginal = verifier._partial_trace(identity, rho)
            self.assertEqual(marginal, [(d*r//3, 0) for r, _ in identity])

    def test_all_seven_principal_minors(self):
        # The first failing minor in each case is the indicated one.
        cases = [
            ((-1,1,1, 0,0, 0,0, 0,0), "0"),
            ((1,-1,1, 0,0, 0,0, 0,0), "1"),
            ((1,1,-1, 0,0, 0,0, 0,0), "2"),
            ((1,1,1, 0,2, 0,0, 0,0), "01"),
            ((1,1,1, 0,0, 0,2, 0,0), "02"),
            ((1,1,1, 0,0, 0,0, 0,2), "12"),
            ((1,1,1, 0,1, 1,0, 0,1), "012"),
        ]
        for coords, subset in cases:
            with self.subTest(subset=subset), self.assertRaises(verifier.VerificationError) as caught:
                verifier._check_psd(coords, "strategy", (0,))
            self.assertIn(f"minor [{subset}]", str(caught.exception))
        verifier._check_psd((1,1,1, 1,0, 0,1, 0,1), "rank one", ())
        data = control()
        for a, sign in enumerate((1, -1)):
            effect = diagonal("1/2", "1/2", "1/2")
            effect[0][2][1], effect[2][0][1] = str(sign), str(-sign)
            data["M"][0][a] = effect
        self.reject(data, r"M .*minor \[02\]")

    def test_schema_conventions_and_visibility(self):
        for key, value, message in (
            ("schema", "other", "schema"), ("model", "werner", "model"),
            ("role", "candidate", "role"), ("v", 1, "rational string"),
            ("v", True, "rational string"), ("v", "1/0", "rational"),
            ("v", "NaN", "rational"), ("v", "-1/1000", "visibility"),
            ("v", "1001/1000", "visibility"),
        ):
            with self.subTest(key=key, value=value):
                data = control()
                data[key] = value
                self.reject(data, message)
        with self.assertRaisesRegex(verifier.VerificationError, "role"):
            verifier.verify_certificate(control(), required_role="advantage")
        for v in ("1", "5/12", str(Q(5,12)+Q(1,10**80))):
            data = control()
            data.update(role="advantage", v=v)
            self.reject(data, "strictly below 5/12")
        data["v"] = str(Q(5,12)-Q(1,10**80))
        self.reject(data, "not strictly negative")

    def test_hermiticity_shape_and_povm_sum(self):
        for key in ("M", "F"):
            for i, j in ((0, 0), (0, 1)):
                data = control()
                data[key][0][0][i][j][1] = "1/9999999999999999999"
                self.reject(data, "non-Hermitian")
            for value in ([], [[]], [[diagonal(0,0,0)[:2]]], [[[["0"]*3]*3]]):
                data = control()
                data[key] = value
                self.reject(data, "array")
            data = control()
            data[key][0][0][0][0][0] = 1
            self.reject(data, "rational string")
        data = control()
        data["F"][0].pop()
        self.reject(data, "dimensions")
        data = control()
        data["F"].pop()
        self.reject(data, "dimensions")
        data = control()
        data["M"][0][0][2][2][0] = "1/3"
        self.reject(data, "sum to identity")

    def test_cli_logs_exit_codes_and_duplicate_fields(self):
        script = Path(verifier.__file__)
        def run(*args):
            proc = subprocess.run([sys.executable, "-I", "-S", "-B", str(script), *args],
                                  capture_output=True, text=True, check=False)
            self.assertEqual(proc.stderr, "")
            return proc.returncode, [json.loads(line) for line in proc.stdout.splitlines()]

        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            directory = Path(tmp)
            code, logs = run(directory)
            self.assertEqual((code, logs[0]["status"]), (2, "NO_INPUT"))
            good = directory / "2-good.json"
            body = json.dumps(control())
            good.write_text(body, encoding="utf-8-sig")
            code, logs = run("--require-role", "control", directory)
            self.assertEqual((code, logs[0]["status"], logs[0]["objective"]), (0, "PASS", "-1/6"))
            code, logs = run("--require-role", "advantage", good)
            self.assertEqual((code, logs[0]["status"]), (1, "FAIL"))
            (directory / "1-bad.json").write_text('{"v":"1/3",' + body[1:], encoding="utf-8")
            code, logs = run(str(directory / "*.json"))
            self.assertEqual((code, [r["status"] for r in logs]), (1, ["FAIL", "PASS"]))
            self.assertIn("duplicate JSON key", logs[0]["error"])


if __name__ == "__main__":
    unittest.main()
