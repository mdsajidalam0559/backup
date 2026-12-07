import sim, numpy as np, copy
from anytime import reduce_basis, in_span
from windows import reads_writes
h,ops=sim.parse('base.kmx'); nq=37; n=len(ops)
GAD={}
for i,op in enumerate(ops):
    if op[0]!='CCX': continue
    t=op[1][2]
    for j in range(i+1,n):
        o=ops[j]; r,wr=reads_writes(o)
        if t not in r and t not in wr:
            if o[0] in ('PUSH_CONDITION','POP_CONDITION'): pass
            continue
        if (o[0]=='CX' and o[1][1]==t) or o[0] in ('X','Z','CZ'): continue
        if o[0]=='HMR': GAD[i]=j
        break
print('gadgets',len(GAD))
rng=np.random.default_rng(2)
lanes=np.unique(np.concatenate([np.arange(4096),rng.choice(sim.NX,4000,replace=False)]))
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
def toint(v): return int.from_bytes(np.packbits(((v[w]>>sh)&np.uint64(1)).astype(np.uint8),bitorder='little').tobytes(),'little')
iu,ju=np.triu_indices(nq,1)
TG=[]
s=sim.Sim(nq,'rand',1)
for i,o in enumerate(ops):
    if i in GAD:
        hh=GAD[i]
        c=copy.deepcopy(s); d=copy.deepcopy(s)
        c.mode='zero'; d.mode='zero'
        c.P[:]=0; d.P[:]=0
        for k in range(i,hh+1):
            c.step(ops[k])
            if k!=i: d.step(ops[k])
        F=(c.P^d.P)&sim.PADMASK
        TG.append((i,toint(F)))
    s.step(o)

print('targets',len(TG),flush=True)
ones=(1<<len(lanes))-1
s=sim.Sim(nq,'rand',1); lvl=0; prev=True; hits={}
for i,o in enumerate(ops):
    if lvl==0 and prev:
        near=[(j,t) for j,t in TG if abs(i-j)<3000 and not (j<=i<=GAD[j]+1)]
        if near:
            W=[toint(s.S[k]) for k in range(nq)]
            B=reduce_basis([ones]+W+[W[a]&W[b] for a,b in zip(iu.tolist(),ju.tolist())])
            for j,t in near:
                if in_span(B,t) is not None:
                    hits.setdefault(j,[]).append(i)
                    if len(hits[j])<=3: print('HIT gadget',j,sim.op_text(ops[j]),'at',i,flush=True)
    nm=o[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(o)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and o[3] is None and lvl==0)
print('done',{j:len(v) for j,v in hits.items()})
