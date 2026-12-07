import numpy as np, lib, time, glob
from lib import *
Ms,ev,V=load_M()
M2=np.sum(Ms*Ms)
def fullK(U):
    A=amat(normalize(U.reshape(-1,N)))
    Q,s,_=np.linalg.svd(A.T,full_matrices=False); Q=Q[:,s>1e-7*s[0]]
    T=Q.T@Ms@Q
    return 1e3*np.sqrt(max(M2-np.sum(T*T),0))
def blockfull(U):
    # per-group full-rank K_r via exact sweeps (C=B)
    R=U.shape[0]; A=amat(normalize(U)); Qs=[]
    for r in range(R):
        Q,s,_=np.linalg.svd(A[r].T,full_matrices=False); Qs.append(Q[:,s>1e-7*s[0]])
    X=[np.zeros((P,P)) for r in range(R)]; E=Ms.copy()
    for sw in range(6):
        for r in range(R):
            E+=X[r]; T=Qs[r].T@E@Qs[r]; mu,Z=np.linalg.eigh(T); mu=np.maximum(mu,0)
            X[r]=Qs[r]@((Z*mu)@Z.T)@Qs[r].T; E-=X[r]
    return 1e3*np.linalg.norm(E)
def rep(name,U,W):
    print(f'{name}: shape {W.shape} err {1e3*err(factors(U,W),Ms):.2f}  fullK-all {fullK(U):.2f}  block-fullrank(6 sweeps) {blockfull(U):.2f}',flush=True)
U,W=load_public(); rep('public(rounded)',U,W)
for f in ['../chem/cont_from_public.npz','../optlab/cont8_60min.npz','../optlab/plain8b.npz','../optlab/cont_sparse5.npz']:
    try:
        d=np.load(f); print(f,d.files, {k:d[k].shape for k in d.files})
        if 'U' in d.files: rep(f,d['U'].astype(float),d['W'].astype(float))
    except Exception as e: print(f,'ERR',e)
for tag in ['5_143_90','6_143_64','8_143_44']:
    try:
        U2,W2=load_adam(tag); rep('adam '+tag,U2,W2)
    except Exception as e: print(tag,'ERR',e)
# greedy backward elimination under full-K metric from public 1144
U,W=load_public(); Uf=normalize(U.reshape(-1,N)); A=amat(Uf); S=A@Ms@A.T
idx=np.arange(len(Uf)); t=time.time()
out={}
while len(idx)>560:
    G=(Uf[idx]@Uf[idx].T)**2; D=np.linalg.inv(G+1e-10*np.eye(len(idx))); Ss=S[np.ix_(idx,idx)]
    DS=D@Ss; DSD=DS@D; d=np.diag(D)
    t1=np.diag(DSD)/d; t2=np.einsum('ij,ji->i',DS@DSD,np.eye(len(idx)))/d
    cost=2*t2-t1**2
    k=4 if len(idx)>720 else 1
    rm=np.argsort(cost)[:k]
    idx=np.delete(idx,rm)
    if len(idx) in (1001,1000,858,715,572):
        e=fullK(Uf[idx]); out[len(idx)]=idx.copy(); print('greedy subset n=',len(idx),'fullK bound',round(e,2),'groups hist',np.bincount(idx//143,minlength=8),time.time()-t,flush=True)
np.savez('subsets.npz',**{f'n{k}':v for k,v in out.items()})
