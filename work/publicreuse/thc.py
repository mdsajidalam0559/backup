"""Relaxed (full-K THC) floor: min over n unit vectors of |M - P_A M P_A|_F, P_A = projector on span{a(u_b)}.
Lower-bounds every (R,B,C) shape with R*B = n built on the same vectors. usage: thc.py init n seconds tag"""
import numpy as np, torch, time, sys, os
import lib
from lib import *
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','4')))
Ms,ev,V=load_M(); KT=800; M2=np.sum(Ms*Ms)
VL=torch.tensor((V[:,:KT]*np.sqrt(np.maximum(ev[:KT],0))).T.copy()); c0=float(np.sum(ev[:KT]**2))
i0=torch.tensor(iu[0]); i1=torch.tensor(iu[1]); s2=torch.tensor(sqrt2)
def exact(U):
    A=amat(normalize(U)); Q,s,_=np.linalg.svd(A.T,full_matrices=False); Q=Q[:,s>1e-7*s[0]]
    T=Q.T@Ms@Q; return 1e3*np.sqrt(max(M2-np.sum(T*T),0))
def loss(Ut,ridge=1e-9):
    Un=Ut/Ut.norm(dim=-1,keepdim=True)
    A=Un[:,i0]*Un[:,i1]*s2
    H=VL@A.T
    G=(Un@Un.T)**2+ridge*torch.eye(len(Un),dtype=Ut.dtype)
    L=torch.linalg.cholesky(G)
    Y=torch.linalg.solve_triangular(L,H.T,upper=False)   # n x KT ; Y Y^T = L^-1 S L^-T
    YY=Y.T@Y  # KT x KT, same nonzero spectrum
    return c0-(YY*YY).sum()
if __name__=='__main__':
    init,n,secs,tag=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),sys.argv[4]
    if init=='pubsub':
        U,_=load_public(); U=U.reshape(-1,N)[np.load('subsets.npz')[f'n{n}']]
    elif init=='sparse':
        sys.path.insert(0,'.'); 
        import importlib.util
        rng=np.random.default_rng(int(sys.argv[5]) if len(sys.argv)>5 else 0)
        # localized seed: one per orbital + pairs sampled by |M| row norm
        off=np.where(iu[0]!=iu[1])[0]; rn=np.linalg.norm(Ms[off],axis=1); pr=rn/rn.sum()
        U=0.02*rng.standard_normal((n,N))
        for b in range(n):
            if b<N: U[b,b]+=1
            else:
                k=rng.choice(len(off),p=pr); th=rng.uniform(0,np.pi); U[b,iu[0][off][k]]+=np.cos(th); U[b,iu[1][off][k]]+=np.sin(th)
    else:
        U=np.load(init)['U'].astype(float).reshape(-1,N)
        if len(U)>n: U=U[:n]
    U=normalize(U); print(tag,'n',len(U),'start exact fullK err',exact(U),flush=True)
    Ut=torch.tensor(U,requires_grad=True)
    o=torch.optim.LBFGS([Ut],lr=1,max_iter=25,history_size=50,line_search_fn='strong_wolfe',tolerance_grad=1e-14,tolerance_change=1e-16)
    t=time.time(); ne=[0]
    while time.time()-t<secs:
        def cl():
            o.zero_grad(); l=loss(Ut); l.backward(); ne[0]+=1; return l
        l=float(o.step(cl).detach())
        print(f'{tag} t={time.time()-t:.0f}s evals={ne[0]} err~{1e3*np.sqrt(max(l,0)):.3f}',flush=True)
        np.savez(f'thc_{tag}.npz',U=Ut.detach().numpy())
    print(tag,'FINAL exact fullK err',exact(Ut.detach().numpy()),flush=True)
