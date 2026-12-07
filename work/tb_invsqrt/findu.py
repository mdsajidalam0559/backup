import sim, numpy as np
from anytime import reduce_basis, in_span
h,ops=sim.parse('base.kmx')
x=np.arange(1,sim.NX+1)
def pack(b):
    b=np.concatenate([b.astype(np.uint8),np.zeros(sim.W*64-sim.NX,np.uint8)])
    return np.packbits(b,bitorder='little').view(np.uint64)
targets={'u={2,3}':pack((x==2)|(x==3)),'x<4':pack(x<4),'x<16':pack(x<16),'x<64':pack(x<64),'v&q6':None}
# full-lane span tests, but sample lanes first: use lanes 0..4095 plus random
rng=np.random.default_rng(1)
lanes=np.unique(np.concatenate([np.arange(4096),rng.choice(sim.NX,4096,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v):
    bits=((v[w]>>sh)&np.uint64(1)).astype(np.uint8)
    return int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
ones=(1<<len(lanes))-1
T={k:toint(v) for k,v in targets.items() if v is not None}
s=sim.Sim(39,'rand',1); lvl=0; hits={k:[] for k in T}
prev=True
for i,op in enumerate(ops):
    if lvl==0 and prev:
        Wv=[toint(s.S[q]) for q in range(39)]
        B=reduce_basis(Wv+[ones])
        for k,t in T.items():
            c=in_span(B,t)
            if c is not None:
                hits[k].append((i,[('1' if j==39 else j) for j in range(40) if (c>>j)&1]))
    nm=op[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(op)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and op[3] is None and lvl==0)
for k in hits: print(k, len(hits[k]), hits[k][:6], hits[k][-3:])
