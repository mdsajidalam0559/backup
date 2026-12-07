import numpy as np, collections
W=32; S=W*64; NT=4; ts=[53662234,55005918,60140097,60915357]
def load(k):
    d=np.fromfile(f'runs/p900/k{k}.probe',dtype=np.uint64)
    nb=len(d)//(NT*900*W); d=d[:nb*NT*900*W].reshape(nb,NT,900,W)
    # -> bool (NT,900,shots)
    b=np.unpackbits(d.view(np.uint8).reshape(nb,NT,900,W*8),axis=3,bitorder='little').astype(bool)
    return b.transpose(1,2,0,3).reshape(NT,900,-1)
KS=list(range(18,36)); data={k:load(k) for k in KS}
np.save('runs/p900_frac.npy', np.array([[data[k][ti].mean(1) for k in KS] for ti in range(NT)]))
for ti,t in enumerate(ts):
    fr=np.array([data[k][ti].mean(1) for k in KS])   # (18,900)
    z=fr==0
    print(f'== t={t}: wires always 0 per k:', ' '.join(f'{k}:{z[i].sum()}' for i,k in enumerate(KS)))
    pats=collections.Counter()
    for q in range(900):
        if z[:,q].any() and not z[:,q].all(): pats[tuple(k for i,k in enumerate(KS) if z[i,q])]+=1
    for p,c in sorted(pats.items(), key=lambda x:(len(x[0]),x[0])): print('   zero for k in',p,':',c,'wires')
