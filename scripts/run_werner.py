"""Bounded N10 control using exactly the N1 finite-primal implementation."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import json
from pathlib import Path
import sys
from time import process_time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/".deps")]
import numpy as np
from src.assemblages import assemblage, direct_trace, mub_effects
from src.finite_sdp import solve_finite
from src.mub_exact import integer_effects
from itertools import product


def main():
    orbit=json.loads((ROOT/"results"/"orbit_extended.json").read_text())
    n1=sum(r["cpu_s"] for r in orbit["rows"])
    if n1 < 10:
        raise RuntimeError("insufficient measured N1 budget before N10")
    start=process_time()
    groups=mub_effects()
    direct=max(np.linalg.norm(assemblage(e,v,"werner")-direct_trace(e,v,"werner"))
               for v in (0,2/3,1) for g in groups for e in g)
    res=solve_finite(groups,"werner",report_almost=True)
    # All arithmetic in Z[i sqrt(3)]. The file supplies 6 P^T; conjugate for P.
    a,b=integer_effects()
    b=-b
    eye=np.eye(3,dtype=np.int64)
    parents=[]
    for lam in product(range(3),repeat=4):
        r=a[np.arange(4),lam].sum(axis=0)
        s=b[np.arange(4),lam].sum(axis=0)
        # S^2=2S selects nine strategies. K/9=(I-S/2)/9, encoded in units 1/108.
        if np.array_equal(r@r-3*s@s,12*r) and np.array_equal(r@s+s@r,12*s):
            parents.append((lam,12*eye-r,-s))
    assert len(parents)==9
    for x,y in product(range(4),range(3)):
        chosen=[k for k in parents if k[0][x]==y]
        assert np.array_equal(sum(k[1] for k in chosen),18*eye-3*a[x,y])
        assert np.array_equal(sum(k[2] for k in chosen),-3*b[x,y])
    assert direct<1e-14 and abs(res["visibility"]-1)<1e-7 and res["gap"]<1e-7
    # The first strict-status invocation took 2.595 wall seconds including
    # imports. Count the whole interval conservatively in this one-thread budget.
    cost=process_time()-start
    prior_upper=2.595
    share=(cost+prior_upper)/(cost+prior_upper+n1)
    assert share<.15
    res.update(direct_trace_error=direct,exact_hidden_states_at_v1=len(parents),
               n10_process_cpu_s=cost,prior_n10_seconds_charged=prior_upper,
               measured_n1_extended_orbit_cpu_s=n1,
               conservative_n10_share=share,accounting="one N10 control, denominator excludes all other N1 studies and shared QA")
    (ROOT/"results"/"werner_control.json").write_text(json.dumps(res,indent=2)+"\n")
    print(json.dumps(res))


if __name__=="__main__":
    main()

