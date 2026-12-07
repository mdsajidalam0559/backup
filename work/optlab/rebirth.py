import sys,numpy as np,time
from opt import *
from cpalt import to_full

def best_atom(Y,starts=6,iters=60):
    # maximize sum_c (u^T Y_c u)^2 over unit u ; Y (C,N,N)
    S=np.einsum('cpq,cqr->pr',Y,Y)
    ev_,V_=np.linalg.eigh(S)
    best=None;bv=-1
    for s in range(starts):
        u=V_[:,-1-s].copy()
        for it in range(iters):
            a=np.einsum('p,cpq,q->c',u,Y,u)
            g=np.einsum('c,cpq,q->p',a,Y,u)
            un=g/np.linalg.norm(g)
            if np.linalg.norm(un-u)<1e-9 or np.linalg.norm(un+u)<1e-9: u=un;break
            u=un
        a=np.einsum('p,cpq,q->c',u,Y,u); v=np.sum(a**2)
        if v>bv: bv=v;best=u.copy()
    return best,bv

def rebirth(U,W,k):
    R,B,C=W.shape
    U=normalize(U)
    F=factors(U,W); E=Ms-F@F.T
    for r in range(R):
        Fr=F.reshape(P,R,C)[:,r,:]
        Y=to_full(E@Fr)
        # utility: weight norm times residual norm of atom vs others in group
        A=amat(U[r])
        util=np.linalg.norm(W[r],axis=1)
        drop=np.argsort(util)[:k]
        for j in drop:
            u,v=best_atom(Y)
            a=np.einsum('p,cpq,q->c',u,Y,u)
            # deflate: remove captured part
            Y=Y-a[:,None,None]*np.outer(u,u)[None]
            U[r,j]=u; W[r,j]=0.0
    return U,W

if __name__=='__main__':
    f=sys.argv[1]; k=int(sys.argv[2]); cycles=int(sys.argv[3]); tl=float(sys.argv[4]); out=sys.argv[5]
    d=np.load(f); U,W=d['U'],d['W']
    print('start',1e3*err(factors(U,W),Ms),flush=True)
    for cyc in range(cycles):
        U,W=rebirth(U,W,k)
        print(' after rebirth',1e3*err(factors(U,W),Ms),flush=True)
        W=fitQ_sweeps(U,W,2)
        U,W,e,h=refine(U,W,tl,tag=f'c{cyc}')
        print('CYCLE',cyc,'exact',e,flush=True)
        np.savez(out,U=U,W=W)
