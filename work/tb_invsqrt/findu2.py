import sim, numpy as np, sys
from anytime import reduce_basis, in_span
h,ops=sim.parse('b1.kmx')
x=np.arange(1,sim.NX+1)
def pack(b):
    b=np.concatenate([b.astype(np.uint8),np.zeros(sim.W*64-sim.NX,np.uint8)])
    return np.packbits(b,bitorder='little').view(np.uint64)
S=lambda *a: np.isin(x,list(a))
R=lambda a,b: (x>=a)&(x<=b)
targets={'{3,8..15}':S(3)|R(8,15),'{1,2,4..7}':S(1,2,4,5,6,7),'{3}':S(3),'8..15':R(8,15),'x<8':x<8,
 '{1,2,4..7,16..63}':S(1,2,4,5,6,7)|R(16,63),'{3,8..63}':S(3)|R(8,63),'16..63':R(16,63),'4..15':R(4,15),'x<32':x<32,'x<2':x<2}
targets={k:pack(v) for k,v in targets.items()}
rng=np.random.default_rng(1)
lanes=np.unique(np.concatenate([np.arange(4096),rng.choice(sim.NX,4096,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v):
    bits=((v[w]>>sh)&np.uint64(1)).astype(np.uint8)
    return int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
ones=(1<<len(lanes))-1
T={k:toint(v) for k,v in targets.items()}
s=sim.Sim(39,'rand',1); lvl=0; hits={k:[] for k in T}; prev=True
for i,op in enumerate(ops):
    if lvl==0 and prev:
        B=reduce_basis([toint(s.S[q]) for q in range(39)]+[ones])
        for k,t in T.items():
            c=in_span(B,t)
            if c is not None: hits[k].append((i,[('1' if j==39 else j) for j in range(40) if (c>>j)&1]))
    nm=op[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(op)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and op[3] is None and lvl==0)
for k in hits: print(k, len(hits[k]), hits[k][:4])
