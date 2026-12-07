import numpy as np, time, sys, torch
from lib import *
torch.set_num_threads(4)

def dictionary():
    # rows: unit vectors u (n_atoms, N); 1- and 2-orbital atoms
    us=[np.eye(N)]
    p,q=np.triu_indices(N,1)
    for s in (1,-1):
        u=np.zeros((len(p),N)); u[np.arange(len(p)),p]=1/np.sqrt(2); u[np.arange(len(p)),q]=s/np.sqrt(2)
        us.append(u)
    return np.concatenate(us)

def top_eig(E,K):
    ev,V=np.linalg.eigh(E)
    return ev[::-1][:K],V[:,::-1][:,:K]

def somp(Dat, L, B):
    # Dat: (P,nA) unit atoms; L (P,K) target; greedily choose B atoms
    nA=Dat.shape[1]
    DL=Dat.T@L            # nA,K
    Qb=np.zeros((Dat.shape[0],0)); QD=np.zeros((0,nA)); QL=np.zeros((0,L.shape[1]))
    sel=[]
    nrm=np.ones(nA)
    for k in range(B):
        proj=DL-QD.T@QL
        sc=np.sum(proj**2,1)/np.maximum(nrm,1e-12)
        sc[sel]=-1; sc[nrm<1e-6]=-1
        j=int(np.argmax(sc)); sel.append(j)
        d=Dat[:,j]-Qb@QD[:,j]
        d/=np.linalg.norm(d)
        qd=d@Dat
        Qb=np.column_stack([Qb,d]); QD=np.vstack([QD,qd]); QL=np.vstack([QL,d@L])
        nrm=nrm-qd**2
    return sel

def fit_Q(A,E,C):
    # A (P,B) atoms; best rank-C PSD Q minimizing ||A Q A^T - E||; return W (B,C)
    Qa,Ra=np.linalg.qr(A)
    T=Qa.T@E@Qa
    mu,Z=np.linalg.eigh(T); mu=mu[::-1][:C]; Z=Z[:,::-1][:,:C]
    mu=np.maximum(mu,0)
    W=np.linalg.solve(Ra,Z*np.sqrt(mu))
    return W, np.sum(mu**2)

def build_group(E,B,C,Dvec,Dat,K):
    lam,Vk=top_eig(E,K)
    L=Vk*np.sqrt(np.maximum(lam,0))
    sel=somp(Dat,L,B)
    U=Dvec[sel]
    W,gain=fit_Q(Dat[:,sel],E,C)
    return U,W,gain

def greedy_init(Ms,R,B,C,K=None,backfit=1,verbose=True):
    Dvec=dictionary(); Dat=amat(Dvec).T.copy()
    K=K or C
    Us=[None]*R; Ws=[None]*R; G=[np.zeros_like(Ms) for _ in range(R)]
    E=Ms.copy()
    for r in range(R):
        U,W,g=build_group(E,B,C,Dvec,Dat,K)
        F=amat(U).T@W; G[r]=F@F.T; E-=G[r]; Us[r]=U; Ws[r]=W
        if verbose: print(f' group {r} err {1e3*np.linalg.norm(E):.2f} mHa',flush=True)
    for it in range(backfit):
        for r in range(R):
            E+=G[r]
            U,W,g=build_group(E,B,C,Dvec,Dat,K)
            F=amat(U).T@W; G[r]=F@F.T; E-=G[r]; Us[r]=U; Ws[r]=W
        if verbose: print(f' backfit {it} err {1e3*np.linalg.norm(E):.2f} mHa',flush=True)
    return np.stack(Us),np.stack(Ws)

def refine(Ms,U,W,iters=500,tlimit=600,verbose=True,fixU=False):
    Mt=torch.tensor(Ms); c0=float(np.sum(Ms*Ms))
    Ut=torch.tensor(U,requires_grad=not fixU); Wt=torch.tensor(W,requires_grad=True)
    i0=torch.tensor(iu[0]); i1=torch.tensor(iu[1]); s2=torch.tensor(sqrt2)
    def loss():
        Un=Ut/Ut.norm(dim=-1,keepdim=True)
        A=Un[...,i0]*Un[...,i1]*s2
        F=torch.einsum('rbp,rbc->prc',A,Wt).reshape(A.shape[-1],-1)
        G=F.T@F
        return (G*G).sum()-2*(F*(Mt@F)).sum()+c0
    params=[Wt] if fixU else [Ut,Wt]
    opt=torch.optim.LBFGS(params,lr=1,max_iter=20,history_size=50,line_search_fn='strong_wolfe',tolerance_grad=1e-12,tolerance_change=1e-15)
    t=time.time()
    for it in range(iters):
        def closure():
            opt.zero_grad(); l=loss(); l.backward(); return l
        l=opt.step(closure)
        if verbose and (it%10==0): print(f'  lbfgs {it} err {1e3*np.sqrt(max(loss().item(),0)):.3f} mHa  t={time.time()-t:.0f}s',flush=True)
        if time.time()-t>tlimit: break
    return Ut.detach().numpy(),Wt.detach().numpy(),1e3*np.sqrt(max(loss().item(),0))

if __name__=='__main__':
    R,B,C=map(int,sys.argv[1:4]); K=int(sys.argv[4]) if len(sys.argv)>4 else C
    bf=int(sys.argv[5]) if len(sys.argv)>5 else 1
    tl=float(sys.argv[6]) if len(sys.argv)>6 else 600
    Ms,_,_=load_M()
    t=time.time()
    U,W=greedy_init(Ms,R,B,C,K=K,backfit=bf)
    print('init time',time.time()-t,'err',1e3*err(factors(U,W),Ms),flush=True)
    np.savez(f'/tmp/claude-1000/advisor3/init_{R}_{B}_{C}_K{K}.npz',U=U,W=W)
    U,W,e=refine(Ms,U,W,tlimit=tl)
    print('final',e)
    np.savez(f'/tmp/claude-1000/advisor3/ref_{R}_{B}_{C}_K{K}.npz',U=U,W=W)
