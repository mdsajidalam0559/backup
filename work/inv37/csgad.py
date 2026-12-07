import sim, numpy as np
from anytime import reduce_basis, in_span
h,ops=sim.parse('base.kmx'); n=len(ops)
G=[(32662,32663,13,14),(34341,34342,20,26),(35289,35290,26,13)]
bw=[i for i,o in enumerate(ops) if o[0] in ('BIT_INVERT','BIT_STORE0','BIT_STORE1','HMR') and o[2]==743]
rng=np.random.default_rng(1)
lanes=np.unique(np.concatenate([np.arange(20000),rng.choice(sim.NX,6000,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v): return int.from_bytes(np.packbits(((v[w]>>sh)&np.uint64(1)).astype(np.uint8),bitorder='little').tobytes(),'little')
ones=(1<<len(lanes))-1
s=sim.Sim(37,'rand',1); tg={}
for i,o in enumerate(ops):
    for (ia,ib,qa,qb) in G:
        if i==ia: tg.setdefault(ia,{})['A']=s.S[qa].copy()
        if i==ib: tg.setdefault(ia,{})['B']=s.S[qb].copy()
    s.step(o)
T={ia:toint(d['A']&d['B']) for ia,d in tg.items()}
win={}
for (ia,ib,qa,qb) in G:
    lo=max([t for t in bw if t<ia]); hi=n; win[ia]=(lo,hi); print('gadget',ia,'b743 window',lo,hi)
s=sim.Sim(37,'rand',1); lvl=0; prev=True
for i,o in enumerate(ops):
    if lvl==0 and prev:
        act=[ia for ia in T if win[ia][0]<i<=win[ia][1]]
        if act:
            B=reduce_basis([toint(s.S[q]) for q in range(37)]+[ones])
            for ia in act:
                c=in_span(B,T[ia])
                if c is not None: print('HIT gadget',ia,'AB affine at',i,[('1' if j==37 else j) for j in range(38) if (c>>j)&1])
    nm=o[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(o)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and o[3] is None and lvl==0)
print('done')
