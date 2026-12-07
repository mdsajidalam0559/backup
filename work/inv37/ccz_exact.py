import sim, numpy as np, sys
from anytime import reduce_basis
h,ops=sim.parse('base.kmx'); nq=37
J=set(int(a) for a in sys.argv[1:])
rng=np.random.default_rng(9)
lanes=np.unique(np.concatenate([np.arange(20000),rng.choice(sim.NX,8000,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v): return int.from_bytes(np.packbits(((v[w]>>sh)&np.uint64(1)).astype(np.uint8),bitorder='little').tobytes(),'little')
iu,ju=np.triu_indices(nq,1); terms=[()]+[(a,) for a in range(nq)]+list(zip(iu.tolist(),ju.tolist()))
for mode,seed in (('rand',1),('rand',5),('zero',0),('one',0)):
  s=sim.Sim(nq,mode,seed)
  for i,o in enumerate(ops):
    if i in J:
        Mv=s.mask(o)&sim.PADMASK; M=toint(Mv); q=o[1]; S=s.S
        def val(t):
            if t==(): return Mv
            if len(t)==1: return S[t[0]]&Mv
            return S[t[0]]&S[t[1]]&Mv
        P=S[q[0]]&S[q[1]]&S[q[2]]&Mv
        B=reduce_basis([toint(val(t)) for t in terms]); tg=toint(P); c=0
        for p,v,cc in B:
            if (tg>>p)&1: tg^=v; c^=cc
        if tg: print(mode,i,'not in span (dense)'); continue
        sol=[terms[k] for k in range(len(terms)) if (c>>k)&1]
        acc=np.zeros(sim.W,np.uint64)
        for t in sol: acc^=val(t)
        print(mode,i,sim.op_text(o),'terms',sol,'mismatch',sim.popcount((acc^P)&Mv))
    s.step(o)
