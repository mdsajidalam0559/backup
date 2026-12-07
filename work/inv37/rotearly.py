import sim, numpy as np
from anytime import reduce_basis, in_span
h,ops=sim.parse('base.kmx')
R=[13675,13770,13911,14050,14571,15308,15848,17025,17469,17623]
rng=np.random.default_rng(1)
lanes=np.unique(np.concatenate([np.arange(20000),rng.choice(sim.NX,6000,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v): return int.from_bytes(np.packbits(((v[w]>>sh)&np.uint64(1)).astype(np.uint8),bitorder='little').tobytes(),'little')
ones=(1<<len(lanes))-1
x=np.arange(1,sim.NX+1); a=np.concatenate([(x<4).astype(np.uint8),np.zeros(sim.W*64-sim.NX,np.uint8)])
A=toint(np.packbits(a,bitorder='little').view(np.uint64))
s=sim.Sim(37,'rand',1); U={}
for i,o in enumerate(ops):
    if i in R: U[i]=toint(s.S[o[1][0]])
    s.step(o)
    if i>17700: break
s=sim.Sim(37,'rand',1); lvl=0; prev=True; hits={}
for i,o in enumerate(ops[:17700]):
    if lvl==0 and prev:
        B=reduce_basis([toint(s.S[q]) for q in range(37)]+[ones])
        if in_span(B,A) is not None:
            for r,u in U.items():
                if r>i and in_span(B,u) is not None: hits.setdefault(r,[]).append(i)
    nm=o[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(o)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and o[3] is None and lvl==0)
for r in R: print(r, hits.get(r,[])[:5])
