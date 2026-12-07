import numpy as np, glob
NQ=900; W=64; NB=25; H=122403952
def load(k):
    out=[]
    for b in range(NB):
        a=np.fromfile(f'd/dump_{k}_{b}.bin',np.uint64)[:NQ*W].reshape(NQ,W)
        out.append(np.unpackbits(a.view(np.uint8).reshape(NQ,W*8),axis=1,bitorder='little'))
    return np.concatenate(out,1).astype(bool)
v=load(H)[837]; pos=np.nonzero(v)[0]; print('positives',len(pos),'of',v.size)
times=sorted(set(int(f.split('_')[1]) for f in glob.glob('d/dump_*_0.bin')))
for k in times:
    B=load(k)
    if k==H: B[837]=False
    P=B[:,pos]; const=np.all(P==P[:,:1],axis=1)
    cand=[q for q in range(NQ) if const[q] and B[q].any()]
    lit={q:(B[q]==P[q,0]) for q in cand}          # literal true where q equals its value on positives
    neg=~v; alive=neg.copy(); chosen=[]
    while alive.any() and cand:
        best=max(cand,key=lambda q:np.count_nonzero(alive & ~lit[q]))
        g=np.count_nonzero(alive & ~lit[best])
        if g==0: break
        chosen.append((best,int(P[best,0]))); alive&=lit[best]
    print(k,'const-on-pos wires',len(cand),'greedy conj size',len(chosen),'uncovered negatives',int(alive.sum()), chosen[:16])
