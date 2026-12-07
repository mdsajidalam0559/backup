import sim, numpy as np, sys
from anytime import reduce_basis, in_span
h,ops=sim.parse(sys.argv[1])
x=np.arange(1,sim.NX+1)
def pack(b):
    b=np.concatenate([b.astype(np.uint8),np.zeros(sim.W*64-sim.NX,np.uint8)])
    return np.packbits(b,bitorder='little').view(np.uint64)
S=lambda *a: np.isin(x,list(a))
targets={'{2,3}':S(2,3),'{1}':S(1),'{1,2,3}':S(1,2,3),'{2}':S(2),'{3}':S(3),'{1,3}':S(1,3),'{1,2}':S(1,2)}
targets={k:pack(v) for k,v in targets.items()}
rng=np.random.default_rng(1)
lanes=np.unique(np.concatenate([np.arange(20000),rng.choice(sim.NX,4000,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v):
    return int.from_bytes(np.packbits(((v[w]>>sh)&np.uint64(1)).astype(np.uint8),bitorder='little').tobytes(),'little')
ones=(1<<len(lanes))-1
T={k:toint(v) for k,v in targets.items()}
nq=37
s=sim.Sim(nq,'rand',1); lvl=0; hits={k:[] for k in T}; prev=True
lim=int(sys.argv[2]) if len(sys.argv)>2 else len(ops)
for i,op in enumerate(ops[:lim]):
    if lvl==0 and prev:
        B=reduce_basis([toint(s.S[q]) for q in range(nq)]+[ones])
        for k,t in T.items():
            c=in_span(B,t)
            if c is not None: hits[k].append((i,[('1' if j==nq else j) for j in range(nq+1) if (c>>j)&1]))
    nm=op[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(op)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and op[3] is None and lvl==0)
for k in hits: print(k, len(hits[k]), hits[k][:5], hits[k][-2:])
