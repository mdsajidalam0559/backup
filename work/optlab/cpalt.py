import numpy as np, time, sys, os
from lib import *
from scipy.stats import ortho_group
Ms,ev,V=load_M()

def to_full(Tp):
    # Tp (P,C) packed -> (C,N,N)
    C=Tp.shape[1]; X=np.zeros((C,N,N))
    X[:,iu[0],iu[1]]=(Tp/sqrt2[:,None]).T
    X[:,iu[1],iu[0]]=(Tp/sqrt2[:,None]).T
    return X

def als_group(T,U,W,sweeps=20,ridge=1e-8):
    # T (C,N,N) symmetric; U (B,N) ; W (B,C). symmetric CP via half-step averaging
    for s in range(sweeps):
        # U update with V=U
        rhs=np.einsum('cpq,bc,bq->bp',T,W,U,optimize=True)
        G=(W@W.T)*(U@U.T)
        Un=np.linalg.solve(G+ridge*np.trace(G)/len(G)*np.eye(len(G)),rhs)
        U=0.5*(U+Un)
        # rescale to unit norm, absorb into W
        nr=np.linalg.norm(U,axis=1); U=U/nr[:,None]; W=W*(nr**2)[:,None]
        # W update exact LS
        A=U[:,iu[0]]*U[:,iu[1]]*sqrt2  # B,P
        Tp=np.stack([T[c][iu] for c in range(T.shape[0])],1)*sqrt2[:,None]
        G=A@A.T
        W=np.linalg.solve(G+ridge*np.trace(G)/len(G)*np.eye(len(G)),A@Tp)
    return U,W

def struct_F(U,W):
    return factors(U,W)

def run(R,B,C,outer=30,sweeps=10,seed=0,init='random',tlimit=600):
    rng=np.random.default_rng(seed)
    K=R*C
    L=V[:,:K]*np.sqrt(ev[:K])
    if init=='random':
        U=rng.standard_normal((R,B,N)); U=normalize(U)
    else:
        from opt import sparse_init
        U,_=sparse_init(R,B,C,seed); U=normalize(U)
    O=ortho_group.rvs(K,random_state=seed)
    T=L@O
    W=np.zeros((R,B,C))
    for r in range(R):
        A=amat(U[r]); W[r]=np.linalg.lstsq(A.T,T[:,r*C:(r+1)*C],rcond=None)[0]
    t=time.time()
    for it in range(outer):
        F=struct_F(U,W)
        Pm,_,Qt=np.linalg.svd(L.T@F); O=Pm@Qt; T=L@O
        delta=np.linalg.norm(F-T)
        print(f' it {it} err {1e3*err(F,Ms):.2f} mHa  delta {delta:.4f}  t={time.time()-t:.0f}',flush=True)
        for r in range(R):
            U[r],W[r]=als_group(to_full(T[:,r*C:(r+1)*C]),U[r],W[r],sweeps)
        if time.time()-t>tlimit: break
    F=struct_F(U,W); print(' final struct err',1e3*err(F,Ms))
    return U,W

if __name__=='__main__':
    R,B,C=map(int,sys.argv[1:4]); outer=int(sys.argv[4]); sweeps=int(sys.argv[5]); init=sys.argv[6]; tl=float(sys.argv[7])
    U,W=run(R,B,C,outer,sweeps,init=init,tlimit=tl)
    np.savez(f'/tmp/claude-1000/advisor3/cpalt_{init}_{R}_{B}_{C}.npz',U=U,W=W)
