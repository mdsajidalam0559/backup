# Can pi/4 * w (w = target support on x<64) be built from <=4 T + S/Z on affine-available functions supported on x<64?
import sim, numpy as np, itertools, pickle, sys
h,ops=sim.parse('b1.kmx')
rng=np.random.default_rng(3)
big=np.concatenate([np.arange(63,20000),rng.choice(np.arange(20000,sim.NX),3000,replace=False)])
lanes=np.concatenate([np.arange(63),big]); w=lanes>>6; sh=(lanes&63).astype(np.uint64)
from smallsupp_lib import nullspace_small
s=sim.Sim(39,'rand',1); lvl=0; prev=True; gens={}
for i,op in enumerate(ops):
    if lvl==0 and prev:
        M=np.array([((s.S[q][w]>>sh)&np.uint64(1)).astype(np.uint8) for q in range(39)]+[np.ones(len(lanes),np.uint8)])
        N=nullspace_small(M)
        if 0<len(N)<=10 and not (9396<=i<=9410):
            for bits in itertools.product([0,1],repeat=len(N)):
                if not any(bits): continue
                c=np.zeros(N.shape[1],np.uint8)
                for b,v in zip(bits,N):
                    if b: c^=v
                f=tuple(((c[:,None]&M).sum(0)%2)[:63].tolist())
                if any(f) and f not in gens: gens[f]=(i,np.flatnonzero(c).tolist())
    nm=op[0]
    if nm=='PUSH_CONDITION': lvl+=1
    elif nm=='POP_CONDITION': lvl-=1
    s.step(op)
    prev=not (nm in ('CX','X','SWAP','Z','CZ','Z_POW','NEG','CCZ','BIT_INVERT') and op[3] is None and lvl==0)
pickle.dump(gens,open('gens63.pkl','wb'))
print('generators',len(gens))
