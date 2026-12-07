import sim, numpy as np
from anytime import reduce_basis, in_span
h,ops=sim.parse('base.kmx')
s=sim.Sim(39,'rand',1); snaps={}
for i,op in enumerate(ops):
    if i in (9357,9397,9386,9348): snaps[i]=s.S.copy()
    s.step(op)
T={}
T['9397 q35&q5']=snaps[9397][35]&snaps[9397][5]
T['9357 q35&q4']=snaps[9357][35]&snaps[9357][4]
T['9386 q34&q0']=snaps[9386][34]&snaps[9386][0]
T['9348 q34&q1']=snaps[9348][34]&snaps[9348][1]
for k,v in T.items(): print(k,'support x=',(np.flatnonzero(sim.unpack(v))+1)[:70])
rng=np.random.default_rng(1)
lanes=np.unique(np.concatenate([np.arange(4096),rng.choice(sim.NX,4096,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v):
    bits=((v[w]>>sh)&np.uint64(1)).astype(np.uint8)
    return int.from_bytes(np.packbits(bits,bitorder='little').tobytes(),'little')
ones=(1<<len(lanes))-1
TI={k:toint(v) for k,v in T.items()}
s=sim.Sim(39,'rand',1); lvl=0; hits={k:[] for k in T}; prev=True
for i,op in enumerate(ops):
    if lvl==0 and prev:
        B=reduce_basis([toint(s.S[q]) for q in range(39)]+[ones])
        for k,t in TI.items():
            c=in_span(B,t)
            if c is not None: hits[k].append((i,[('1' if j==39 else j) for j in range(40) if (c>>j)&1]))
    nm=op[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(op)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and op[3] is None and lvl==0)
for k in hits: print(k, len(hits[k]), hits[k][:6])
