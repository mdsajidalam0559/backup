import sim, numpy as np
from anytime import reduce_basis, in_span
h,ops=sim.parse('base.kmx'); n=len(ops); nq=37
G={32662:(32661,5,32662,13,32663,14,32656),34341:(34340,13,34341,20,34342,26,32819)}
rng=np.random.default_rng(1)
lanes=np.unique(np.concatenate([np.arange(4096),rng.choice(sim.NX,4000,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v): return int.from_bytes(np.packbits(((v[w]>>sh)&np.uint64(1)).astype(np.uint8),bitorder='little').tobytes(),'little')
ones=(1<<len(lanes))-1
s=sim.Sim(nq,'rand',1); vals={}
for i,o in enumerate(ops):
    for g,(i1,q1,i2,q2,i3,q3,lo) in G.items():
        for (ii,qq) in ((i1,q1),(i2,q2),(i3,q3)):
            if i==ii: vals.setdefault(g,{})[ii]=s.S[qq].copy()
    s.step(o)
T={}
for g,(i1,q1,i2,q2,i3,q3,lo) in G.items():
    d=vals[g]; T[g]=(toint(d[i1]&d[i2]&d[i3]),lo)
iu,ju=np.triu_indices(nq,1)
s=sim.Sim(nq,'rand',1); lvl=0; prev=True
for i,o in enumerate(ops):
    if lvl==0 and prev and i>32656:
        W=[toint(s.S[k]) for k in range(nq)]
        B=reduce_basis([ones]+W+[W[a]&W[b] for a,b in zip(iu.tolist(),ju.tolist())])
        for g,(t,lo) in T.items():
            if i>lo and in_span(B,t) is not None: print('HIT',g,'at',i,flush=True)
    nm=o[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(o)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and o[3] is None and lvl==0)
print('done')
