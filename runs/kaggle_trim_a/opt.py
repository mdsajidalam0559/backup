import numpy as np, time, sys, torch
from lib import *
import os; torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS","4")))
Ms,ev,V=load_M()
KT=800
VL=torch.tensor((V[:,:KT]*np.sqrt(np.maximum(ev[:KT],0))).T.copy())  # KT x P
c0=float(np.sum(ev[:KT]**2))
i0=torch.tensor(iu[0]); i1=torch.tensor(iu[1]); s2=torch.tensor(sqrt2)

def Ft(Ut,Wt):
    Un=Ut/Ut.norm(dim=-1,keepdim=True)
    A=Un[...,i0]*Un[...,i1]*s2
    return torch.einsum('rbp,rbc->prc',A,Wt).reshape(A.shape[-1],-1)
def lossF(F):
    G=F.T@F; H=VL@F
    return (G*G).sum()-2*(H*H).sum()+c0

def fitQ_sweeps(U,W,sweeps=3):
    # exact block rank-C PSD updates
    R,B,C=W.shape
    A=amat(normalize(U))
    Gs=[]; Fs=[A[r].T@W[r] for r in range(R)]
    E=Ms-sum(F@F.T for F in Fs)
    for s in range(sweeps):
        for r in range(R):
            E+=Fs[r]@Fs[r].T
            Qa,Ra=np.linalg.qr(A[r].T)
            T=Qa.T@E@Qa
            mu,Z=np.linalg.eigh(T); mu=np.maximum(mu[::-1][:C],0); Z=Z[:,::-1][:,:C]
            W[r]=np.linalg.solve(Ra,Z*np.sqrt(mu))
            Fs[r]=A[r].T@W[r]; E-=Fs[r]@Fs[r].T
        print(f'  Qsweep {s} err {1e3*np.linalg.norm(E):.2f}',flush=True)
    return W

def refine(U,W,tlimit=600,tag=''):
    Ut=torch.tensor(U,requires_grad=True); Wt=torch.tensor(W,requires_grad=True)
    opt=torch.optim.LBFGS([Ut,Wt],lr=1,max_iter=50,history_size=100,line_search_fn='strong_wolfe',tolerance_grad=1e-14,tolerance_change=1e-16)
    t=time.time(); n=[0]; hist=[]
    while time.time()-t<tlimit:
        def closure():
            opt.zero_grad(); l=lossF(Ft(Ut,Wt)); l.backward(); n[0]+=1; return l
        l=opt.step(closure)
        e=1e3*np.sqrt(max(l.item(),0)); hist.append((time.time()-t,n[0],e))
        print(f'  {tag} t={time.time()-t:.0f}s evals={n[0]} err~{e:.3f} mHa',flush=True)
    U=Ut.detach().numpy(); W=Wt.detach().numpy()
    return U,W,1e3*err(factors(U,W),Ms),hist

def random_init(R,B,C,seed=0):
    rng=np.random.default_rng(seed)
    U=rng.standard_normal((R,B,N)); W=rng.standard_normal((R,B,C))*0.01
    return U,W

def sparse_init(R,B,C,seed=0,kmax=3,noise=0.02):
    rng=np.random.default_rng(seed)
    off=np.where(iu[0]!=iu[1])[0]
    rn=np.linalg.norm(Ms[off],axis=1); pr=rn/rn.sum()
    pp,qq=iu[0][off],iu[1][off]
    U=noise*rng.standard_normal((R,B,N))
    for r in range(R):
        perm=rng.permutation(N)
        for b in range(B):
            if b<N:   # one vector per orbital, maybe with partner
                p=perm[b]; U[r,b,p]+=1.0
                if rng.random()<0.5:
                    # partner from strongest coupled pair
                    cand=np.where((pp==p)|(qq==p))[0]; k=cand[rng.choice(len(cand),p=pr[cand]/pr[cand].sum())]
                    q=qq[k] if pp[k]==p else pp[k]; U[r,b,q]+=rng.uniform(-1,1)
            else:
                k=rng.choice(len(off),p=pr); p,q=pp[k],qq[k]
                th=rng.uniform(0,np.pi); U[r,b,p]+=np.cos(th); U[r,b,q]+=np.sin(th)
                if kmax>2 and rng.random()<0.3:
                    cand=np.where((pp==q)|(qq==q))[0]; k2=cand[rng.choice(len(cand),p=pr[cand]/pr[cand].sum())]
                    s=qq[k2] if pp[k2]==q else pp[k2]; U[r,b,s]+=rng.uniform(-0.6,0.6)
    W=np.zeros((R,B,C)); W[:,:C,:]=np.eye(C)[None]*0.01
    W=W+0.001*rng.standard_normal((R,B,C))
    return U,W

if __name__=='__main__':
    mode=sys.argv[1]; R,B,C=map(int,sys.argv[2:5]); tl=float(sys.argv[5]); seed=int(sys.argv[6]) if len(sys.argv)>6 else 0
    if mode=='random': U,W=random_init(R,B,C,seed)
    elif mode=='sparse': U,W=sparse_init(R,B,C,seed)
    elif mode=='file':
        d=np.load(sys.argv[7]); U,W=d['U'],d['W']
    if mode!='file': W=fitQ_sweeps(U,W,3)
    print('start err',1e3*err(factors(U,W),Ms),flush=True)
    U,W,e,h=refine(U,W,tl,tag=mode)
    print('FINAL',mode,(R,B,C),'exact err mHa',e,flush=True)
    np.savez(f'/home/sajid/Work/google_quantum_ai/work/optlab/out_{mode}_{R}_{B}_{C}_s{seed}.npz',U=U,W=W,hist=np.array(h))
