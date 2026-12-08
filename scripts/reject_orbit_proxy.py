"""Exact counterexample to calibrating a finite Clifford witness with a training mean."""
from fractions import Fraction as F
from itertools import permutations
from pathlib import Path
import json
from hashlib import sha256


def evaluate(root):
    """Use a rationalized seed and exact Clifford phases on z=(1,1,0)/sqrt(2)."""
    path=root/"results"/"large_orbits.json"
    raw=json.loads(path.read_text(encoding="utf8"))["seeds"]["hesse"]["fitted_score_before_bob_transpose_and_normalization"]
    grid=10**8
    real=[[[round(F(str(x))*grid) for x in row] for row in mat] for mat in raw["real"]]
    imag=[[[round(F(str(x))*grid) for x in row] for row in mat] for mat in raw["imag"]]
    for a in range(len(real)):
        for i in range(3):
            imag[a][i][i]=0
            for j in range(i):
                real[a][i][j]=real[a][j][i]
                imag[a][i][j]=-imag[a][j][i]
    A=B=F(0)
    roots=(F(1732050,10**6),F(1732051,10**6))
    assert roots[0]**2<3<roots[1]**2
    labels=[]
    # For each U, s=z^T U up to its real normalization. Each entry is
    # represented by the exponents of the roots of unity appearing in its sum.
    for basis in range(4):
        for perm in permutations(range(3)):
            for a in range(3):
                for b in range(3):
                    diag=(0,a,b)
                    if basis==0:
                        s=[[diag[j]] if perm[j]!=2 else [] for j in range(3)]
                    else:
                        # The row-2 fiducial phase disappears because z_2=0.
                        s=[[diag[j],diag[j]+perm[j]] for j in range(3)]
                    common=4*(3 if basis else 1)*grid*216
                    trial=[]
                    for re,im in zip(real,imag):
                        a0=a1=0
                        for i in range(3):
                            for j in range(3):
                                for u in s[i]:
                                    for v in s[j]:
                                        k=(u-v)%3
                                        a0+=(2,-1,-1)[k]*re[i][j]
                                        a1+=(0,-1,1)[k]*im[i][j]
                        trial.append((a0,a1))
                    # Using a fixed rational approximation only selects a label.
                    label=max(range(len(trial)),key=lambda i:10**6*trial[i][0]+1732051*trial[i][1])
                    labels.append(label)
                    a0,a1=trial[label]
                    A+=F(a0,common)
                    B+=F(a1,common)
    lower=A+B*roots[B<0]
    shift=F(181,200)
    assert len(labels)==216 and lower>shift
    return dict(kind="exact rejection of one rounded training-calibrated finite witness",
                parent_record_sha256=sha256(path.read_bytes()).hexdigest(),
                functional="F[x,a]=(shift*I-(U_x H[a] U_x^dagger)^T)/216",
                shift=str(shift),grid=grid,H_real_numerators=real,H_imag_numerators=imag,
                ray="(1,1,0)/sqrt(2)",labels=labels,score="A+B*sqrt(3)",
                A=str(A),B=str(B),score_lower=str(lower),score_lower_decimal=float(lower),
                strategy_expectation_upper=str(shift-lower),
                strategy_expectation_upper_decimal=float(shift-lower))


if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    out=evaluate(root)
    (root/"results"/"rejected_proxy.json").write_text(json.dumps(out,indent=1)+"\n",encoding="utf8")
    print(out["score_lower_decimal"],out["strategy_expectation_upper_decimal"])

