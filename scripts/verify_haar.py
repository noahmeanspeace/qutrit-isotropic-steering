"""80-digit direct cubature on an unequal-weight, complex four-outcome POVM."""
from pathlib import Path
import json
import mpmath as mp


def audit(dps=80):
    with mp.workdps(dps):
        eye=mp.eye(3)
        q=mp.matrix([1,2,3,4])
        h=mp.eye(4)-2*q*q.H/(q.H*q)[0]
        d=mp.diag([1,mp.j,(3+4*mp.j)/5])
        vectors=[d*mp.matrix([h[a,j] for j in range(3)]) for a in range(4)]
        alpha=[mp.norm(v)**2 for v in vectors]
        rays=[w/mp.norm(w) for w in vectors]
        p=[v*v.H for v in rays]
        a=mp.mpf(302)/9375
        b=-mp.mpf(36)/3125
        v=mp.mpf(4421)/12500
        frame=mp.matrix(9)
        for i in range(9):
            for j in range(9):
                frame[i,j]=sum(w*P[i//3,i%3]*P[j%3,j//3] for w,P in zip(alpha,p))
        solve=(a+b)*(a*mp.eye(9)+b*frame)**(-1)
        g=[]
        for P in p:
            vec=solve*mp.matrix([P[i//3,i%3] for i in range(9)])
            g.append(mp.matrix([[vec[3*i+j] for j in range(3)] for i in range(3)]))
        moments=[mp.zeros(3) for _ in p]
        cut=mp.mpf(2)/5
        # Boole quadrature integrates degree <=5, including the radial density.
        for j,(axis,wj) in enumerate(zip(rays,alpha)):
            orth=[]
            for k in range(3):
                u=eye[:,k]-axis*(axis.H*eye[:,k])[0]
                for y in orth:
                    u-=y*(y.H*u)[0]
                if mp.norm(u)>mp.mpf("1e-25"):
                    orth.append(u/mp.norm(u))
                if len(orth)==2:
                    break
            x,y=orth
            six=[x,y]+[(x+s*y)/mp.sqrt(2) for s in (1,-1,mp.j,-mp.j)]
            for low,high,keep in ((0,cut,False),(cut,1,True)):
                for k,coef in enumerate((7,32,12,32,7)):
                    t=low+(high-low)*k/4
                    weight=wj*2*(1-t)*t*(high-low)*coef/(90*24)
                    for u in six:
                        for phase in (1,-1,mp.j,-mp.j):
                            z=mp.sqrt(t)*axis+phase*mp.sqrt(1-t)*u
                            out=weight*z*z.H
                            if keep:
                                moments[j]+=out
                            else:
                                for i in range(len(p)):
                                    moments[i]+=alpha[i]*(z.H*g[i]*z)[0]*out
        err=max(mp.norm(m-w*(v*P/3+(1-v)*eye/9)) for m,w,P in zip(moments,alpha,p))
        return dict(visibility="4421/12500",scope="all POVMs by analytic proof in docs/derivation.md",
                    coefficient_a="302/9375",coefficient_b="-36/3125",neumann_ratio="54/151",
                    hidden_rays="normalized Haar on CP2; Bob receives Q transpose",
                    test_frame="first three columns of real 4D Householder reflector (1,2,3,4); complex phases",
                    weights=[mp.nstr(w,24) for w in alpha],quadrature="5 Boole radial nodes on each interval; 6 Pauli directions x 4 phases",
                    decimal_precision=dps,max_frobenius_residual=mp.nstr(err,12))


if __name__=="__main__":
    data=audit()
    if mp.mpf(data["max_frobenius_residual"])>=mp.mpf("1e-68"):
        raise ArithmeticError(data)
    (Path(__file__).resolve().parents[1]/"results"/"haar_audit.json").write_text(
        json.dumps(data,indent=2)+"\n",encoding="utf8")
    print(json.dumps(data))

