from fractions import Fraction
from pathlib import Path
import numpy as np
from scripts.reject_orbit_proxy import evaluate
from scripts.search_large_orbits import rotations


def test_explicit_single_strategy_disproves_training_calibration():
    out=evaluate(Path(__file__).resolve().parents[1])
    assert Fraction(out["strategy_expectation_upper"]) < Fraction(-27,1000)
    h=(np.array(out["H_real_numerators"])+1j*np.array(out["H_imag_numerators"]))/out["grid"]
    u=rotations(0)["clifford"]
    chosen=h[out["labels"]]
    s=(u@chosen@u.conj().swapaxes(1,2)).mean(axis=0).T
    z=np.array([1.,1.,0.])/np.sqrt(2)
    exact=float(Fraction(out["A"]))+np.sqrt(3)*float(Fraction(out["B"]))
    assert abs((z@s@z).real-exact)<1e-14

