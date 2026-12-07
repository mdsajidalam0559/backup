# enumerate affine-available functions (any level-0 epoch) whose support lies within x<64 (sampled check), print distinct supports
import sim, numpy as np
h,ops=sim.parse('b1.kmx')
rng=np.random.default_rng(3)
big=rng.choice(np.arange(63,sim.NX),3000,replace=False)
lanes=np.concatenate([np.arange(63),big])  # lanes 0..62 = x 1..63
w=lanes>>6; sh=(lanes&63).astype(np.uint64)
s=sim.Sim(39,'rand',1); lvl=0; prev=True; supports={}
def nullspace_small(M):
    # M: (nfeat, nlanes) uint8 ; find combos c with c·M[:,big]=0 ; return basis of combos
    A=M[:,63:].copy(); n=A.shape[0]
    comb=np.eye(n,dtype=np.uint8)
    r=0
    for col in range(A.shape[1]):
        nz=np.flatnonzero(A[r:,col])
        if len(nz)==0: continue
        k=r+nz[0]
        A[[r,k]]=A[[k,r]]; comb[[r,k]]=comb[[k,r]]
        m=A[:,col].astype(bool); m[r]=False
        A[m]^=A[r]; comb[m]^=comb[r]
        r+=1
        if r==n: break
    return comb[r:]
for i,op in enumerate(ops):
    if lvl==0 and prev:
        M=np.array([((s.S[q][w]>>sh)&np.uint64(1)).astype(np.uint8) for q in range(39)]+[np.ones(len(lanes),np.uint8)])
        N=nullspace_small(M)
        for c in N:
            f=(c[:,None]&M).sum(0)%2
            sup=tuple(np.flatnonzero(f[:63])+1)
            if sup and sup not in supports: supports[sup]=(i,list(np.flatnonzero(c)))
    nm=op[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(op)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and op[3] is None and lvl==0)
print(len(supports))
for sup,(i,c) in sorted(supports.items(), key=lambda kv: len(kv[0]))[:80]:
    print(len(sup), sup if len(sup)<20 else (sup[:10],'...'), 'at', i, c)
