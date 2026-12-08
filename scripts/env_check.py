import importlib.metadata as meta
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/".deps")]
import psutil
import numpy as np
from scipy import sparse


def main():
    versions={}
    for name in ("Mosek","clarabel","scs","cvxopt","cvxpy","numpy","scipy","sympy",
                 "mpmath","python-flint","pytest","matplotlib","numba"):
        try:
            versions[name]=meta.version(name)
        except meta.PackageNotFoundError:
            versions[name]=None
    import clarabel
    import scs
    # Minimum x subject to diag(x-1,x-1) >= 0, enforcing a real PSD cone.
    a=sparse.csc_matrix([[-1.],[0.],[-1.]])
    b=np.array([-1.,0.,-1.])
    c=np.array([1.])
    opt=clarabel.DefaultSettings()
    opt.verbose=False
    opt.max_threads=1
    cl=clarabel.DefaultSolver(sparse.csc_matrix((1,1)),c,a,b,
                                [clarabel.PSDTriangleConeT(2)],opt).solve()
    s=scs.solve(dict(A=a,b=b,c=c),dict(s=[2]),verbose=False,eps_abs=1e-8,eps_rel=1e-8)
    assert str(cl.status)=="Solved" and abs(cl.x[0]-1)<1e-7
    assert s["info"]["status"]=="solved" and abs(s["x"][0]-1)<1e-7
    d=dict(timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
           python=sys.executable,version=sys.version,os=platform.platform(),
           cpu_logical=psutil.cpu_count(),ram_bytes=psutil.virtual_memory().total,
           available_ram_at_probe=psutil.virtual_memory().available,packages=versions,
           local_dependencies=".deps",baseline_solver="Clarabel",
           blas_threads_search=1, native_psd_probe={"Clarabel":str(cl.status),"SCS":s["info"]["status"]})
    (ROOT/"env_check.json").write_text(json.dumps(d,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()

