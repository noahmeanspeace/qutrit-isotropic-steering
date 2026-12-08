"""Exact spectral decomposition of the full four-MUB compatibility problem."""
from itertools import product
import numpy as np
import sympy as sp


def integer_effects():
    # Each Bob projector is (A+i sqrt(3) B)/6.
    a = np.zeros((4,3,3,3),dtype=np.int64)
    b = np.zeros_like(a)
    for j in range(3):
        a[0,j,j,j] = 6
    for x,y,i,j in product(range(3),repeat=4):
        e = (x*(j*j-i*i)+y*(j-i)) % 3
        a[x+1,y,i,j] = [2,-1,-1][e]
        b[x+1,y,i,j] = [0,1,-1][e]
    return a,b


def symbolic_baseline():
    a,b = integer_effects()
    eye = np.eye(3,dtype=np.int64)
    strata = {0:0,1:0}
    blocks = []
    for choice in product(range(3),repeat=4):
        r,s = a[np.arange(4),choice].sum(axis=0), b[np.arange(4),choice].sum(axis=0)
        r2,s2 = r@r-3*s@s, r@s+s@r
        assert r.trace()==24 and r2.trace()==8*36
        # Newton's identity for det(S) using Tr(S^3).
        tr3 = (r2@r-3*s2@s).trace()
        assert tr3 % 216 == 0
        det = sp.Rational(4**3-3*4*8+2*int(tr3//216),6)
        assert det in strata
        strata[det] += 1
        if det==1:
            blocks.append((choice, r,s,r2,s2))
    top = (3+sp.sqrt(5))/2
    other = 3-top
    den = (top-1)*(top-other)
    v = (3*top-4)/8
    # For each outcome sum top-eigenprojectors H=(S-I)(S-other I)/den.
    # H/72 are subnormalized hidden states.
    for x,y in product(range(4),range(3)):
        match = [k for k in blocks if k[0][x]==y]
        r,s,r2,s2 = [sum(k[i] for k in match) for i in range(1,5)]
        for i,j in product(range(3),repeat=2):
            for q1,q2,identity,projector in ((r,r2,int(i==j),a[x,y,i,j]),(s,s2,0,b[x,y,i,j])):
                numerator = (sp.Rational(int(q2[i,j]),36)-(1+other)*sp.Rational(int(q1[i,j]),6)
                             +len(match)*other*identity)
                target = v*int(projector)/18+(1-v)*identity/9
                assert sp.expand(numerator-72*den*target)==0
    return {int(k):v for k,v in strata.items()}

