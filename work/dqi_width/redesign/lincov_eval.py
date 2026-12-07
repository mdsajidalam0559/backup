import numpy as np, sys
P=np.load('../peaks_anf3.npy'); A,B=P[:,0],P[:,1]
inl=(A>=37400000)&(B<=43000000)
C=np.fromfile(sys.argv[1],dtype=np.int64).reshape(-1,4); R=np.fromfile(sys.argv[2],dtype=np.uint8)
G=int(sys.argv[3]) if len(sys.argv)>3 else 2000
cov=np.zeros(len(P),int); best=[]
for i,((w,s,c1,r),res) in enumerate(zip(C,R)):
    end=-1
    if res&2: end=max(end, min((r//G)*G, c1))
    if res&1 and (c1//G)*G <= r: end=max(end, (c1//G)*G)
    if end<0: continue
    i0=np.searchsorted(A,s); i1=np.searchsorted(B,end,side='right')-1
    if i1>=i0: cov[i0:i1+1]+=1; best.append((i0,i1,i,end))
for nm,mask in [('non-loop',~inl),('loop',inl)]:
    nl=np.flatnonzero(mask); unc=nl[cov[nl]==0]
    print(nm,'ranges',len(nl),'covered',(cov[nl]>0).sum(),'uncovered ops',int((B-A)[unc].sum()))
    if len(unc):
        g=np.split(unc, np.flatnonzero(np.diff(unc)>1)+1); print(' uncovered runs',len(g))
        for x in g[:40]: print(f'  {A[x[0]]/1e6:8.3f}M-{B[x[-1]]/1e6:8.3f}M ranges {len(x)} ops {int((B-A)[x].sum())}')
np.save(sys.argv[2]+'.cov.npy',cov)
import pickle; pickle.dump(best,open(sys.argv[2]+'.best.pkl','wb'))
