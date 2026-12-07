import sim, numpy as np, sys
from anytime import reduce_basis, in_span
h,ops=sim.parse('base.kmx'); nq=37
rng=np.random.default_rng(2)
lanes=np.unique(np.concatenate([np.arange(4096),rng.choice(sim.NX,4000,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v): return int.from_bytes(np.packbits(((v[w]>>sh)&np.uint64(1)).astype(np.uint8),bitorder='little').tobytes(),'little')
iu,ju=np.triu_indices(nq,1)
s=sim.Sim(nq,'rand',1)
for i,o in enumerate(ops):
    if o[0]=='CCZ':
        M=toint(s.mask(o)); q=o[1]
        W=[toint(s.S[k])&M for k in range(nq)]
        p=W[q[0]]&W[q[1]]&W[q[2]]
        B=reduce_basis([M]+W+[W[a]&W[b] for a,b in zip(iu.tolist(),ju.tolist())])
        c=in_span(B,p)
        print(i, sim.op_text(o), 'active', bin(M).count('1'), 'QUADRATIC' if c is not None else '-', flush=True)
    s.step(o)
