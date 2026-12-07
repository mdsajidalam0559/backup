import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from chain4 import *
k=int(sys.argv[1]); mode=sys.argv[2]
m=model(k); tl=list(np.nonzero(m['tail'])[0])
for label,drop in (('with tail',{}),('drop all tail',{k:tl})):
    for both in (0,1):
        rng=np.random.default_rng(0)
        sides=None
        S=System([k],drop,rng)
        if both:   # relaxation: add the missing side variables too (cross term ignored)
            pass
        # rank of non-u columns
        E=Elim(); nu_rank=0
        rows=[(row & ((1<<min(S.uvar.values()))-1), rhs) for row,rhs,key in S.eqs]
        # column rank = row rank of the restricted matrix
        E2=Elim(); r=0; incons=0
        for v,b in rows:
            vv,bb=E2.red(v,b)
            if vv: E2.piv[vv.bit_length()-1]=(vv,bb); r+=1
            elif bb: incons+=1
        print(k,label,'unknowns(non-u)',min(S.uvar.values()),'rank',r,'eqs',len(rows),'inconsistent eq (no flips)',incons,flush=True)
        break
