"""Recoverable diagnostic on continuous orbits. Values are quadrature estimates."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import json
import argparse
from time import process_time
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/".deps")]
from src.orbit_search import quadrature, orbit_ratio, fit_witness, optimal_effects


def frame(vecs):
    return np.einsum("ai,aj->aij",vecs,vecs.conj())


def seed_povm(name):
    if name=="pvm":
        return frame(np.eye(3))
    if name=="tetra":
        return frame(np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/2)
    if name=="hesse":
        seed=np.array([0,1,-1])/np.sqrt(6)
        return frame(np.array([np.roll(seed*np.exp(2j*np.pi*k*np.arange(3)/3),j)
                               for j in range(3) for k in range(3)]))
    n, seed = map(int,name.split("_")[1:])
    rng=np.random.default_rng(seed)
    v=rng.normal(size=(n,3))+1j*rng.normal(size=(n,3))
    if name.startswith("near"):
        v[:3] = np.eye(3)
        v[3:] *= 0.14
    return frame(np.linalg.qr(v)[0])


def atomic(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=1,allow_nan=False),encoding="utf8")
    tmp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--extended",action="store_true")
    args=parser.parse_args()
    train=quadrature(8,302)
    holds=[quadrature(11,i) for i in [7888,9911,1326,4552]]
    names=["pvm","near_4_14","random_4_44","tetra","random_5_54","random_6_64",
           "hesse","random_9_94","near_5_515","random_4_41","random_7_401"]
    if args.extended:
        names=[f"{typ}_{n}_{seed}" for n in range(4,10)
               for typ in ("random","near") for seed in (2701,7183,4901,6431)]
    rows=[]
    for name in names:
        path=ROOT/"checkpoints"/f"orbit_{name}.json"
        old=json.loads(path.read_text()) if path.exists() else {}
        e=seed_povm(name) if not old else np.array(old["M_real"])+1j*np.array(old["M_imag"])
        w= None if not old else np.array(old["w"])
        hist=old.get("history",[])
        for step in range(len(hist),len(hist) if old.get("stopped") else 3):
            start=process_time()
            if step:
                ratio=orbit_ratio(e,w,train)
                try:
                    e=optimal_effects(w,ratio)
                except RuntimeError as exc:
                    hist.append(dict(step=step,status=str(exc),decision="discard update",
                                     cpu_s=process_time()-start))
                    atomic(path,dict(name=name,M_real=e.real.tolist(),M_imag=e.imag.tolist(),
                                     w=w.tolist(),history=hist,stopped=True))
                    break
            w,diagnostics=fit_witness(e,train,w)
            vals=[orbit_ratio(e,w,q) for q in holds]
            hist.append(dict(step=step,training=orbit_ratio(e,w,train),
                             heldout=vals,mean=float(np.mean(vals)),fitting=diagnostics,
                             outcome_traces=np.trace(e,axis1=1,axis2=2).real.tolist(),
                             cpu_s=process_time()-start))
            atomic(path,dict(name=name,M_real=e.real.tolist(),M_imag=e.imag.tolist(),
                             w=w.tolist(),history=hist))
        rows.extend(dict(seed=name,**row) for row in hist)
        print(name,[r.get("mean",r.get("status")) for r in hist],flush=True)
    output="orbit_extended.json" if args.extended else "orbit_search.json"
    atomic(ROOT/"results"/output,dict(scope="continuous unitary orbit; diagnostic only",
           training_rays=len(train),holdout_rays_per_scramble=len(holds[0]),rows=rows))


if __name__=="__main__":
    main()

