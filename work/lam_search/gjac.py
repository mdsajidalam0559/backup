"""Jacobi (pairwise Givens, global 1D search) minimisation of sum_c ||M O e_c||_1^2 from perturbed/random gauge starts."""
import numpy as np, sys, time
z=np.load('/home/sajid/Work/google_quantum_ai/work/v10/stage/dfthcsos/submission.npz')
w=z['W'].astype(float); wB=z['H2_I'].astype(float); R,B,C=w.shape
Mall=np.concatenate([w,wB[:,None,:]],1)
TH=np.linspace(-np.pi/2,np.pi/2,361)[:-1]; CT,ST=np.cos(TH),np.sin(TH)
def obj(M): return (np.abs(M).sum(0)**2).sum()
def pair_opt(a,b):
    f=np.abs(a[:,None]*CT+b[:,None]*ST).sum(0)**2+np.abs(-a[:,None]*ST+b[:,None]*CT).sum(0)**2
    k=f.argmin()
    # refine by golden section in +-1 grid step
    g=lambda t:(np.abs(a*np.cos(t)+b*np.sin(t)).sum())**2+(np.abs(-a*np.sin(t)+b*np.cos(t)).sum())**2
    lo,hi=TH[k]-np.pi/360,TH[k]+np.pi/360
    for _ in range(40):
        m1=lo+0.382*(hi-lo); m2=lo+0.618*(hi-lo)
        if g(m1)<g(m2): hi=m2
        else: lo=m1
    t=0.5*(lo+hi); return t,g(t)
def jacobi(M,sweeps=30,tol=1e-12,rng=None):
    M=M.copy(); C=M.shape[1]
    for s in range(sweeps):
        f0=obj(M)
        prs=[(i,j) for i in range(C) for j in range(i+1,C)]
        if rng is not None: rng.shuffle(prs)
        for i,j in prs:
            a,b=M[:,i].copy(),M[:,j].copy()
            cur=np.abs(a).sum()**2+np.abs(b).sum()**2
            t,v=pair_opt(a,b)
            if v<cur-1e-14:
                M[:,i]=a*np.cos(t)+b*np.sin(t); M[:,j]=-a*np.sin(t)+b*np.cos(t)
        f1=obj(M)
        if f0-f1<tol: break
    return M,s
if __name__=='__main__':
    r=int(sys.argv[1]); mode=sys.argv[2]; n=int(sys.argv[3]); rng=np.random.default_rng(int(sys.argv[4]) if len(sys.argv)>4 else 0)
    M0=Mall[r]; G=M0@M0.T; print('r',r,'cur',obj(M0),'L1(G)',np.abs(G).sum(),flush=True)
    for it in range(n):
        if mode=='haar':
            O,_=np.linalg.qr(rng.standard_normal((C,C)))
        else:
            eps=float(mode); A=rng.standard_normal((C,C)); A=A-A.T
            from scipy.linalg import expm; O=expm(eps*A)
        t=time.time(); M,s=jacobi(M0@O,rng=rng)
        print(it,mode,'start',obj(M0@O),'end %.6f'%obj(M),'d=%.3e'%(obj(M)-obj(M0)),'sweeps',s,'%.0fs'%(time.time()-t),flush=True)
        if obj(M)<obj(M0)-1e-10: np.save(f'gauge_better_r{r}_{it}.npy',M); print('IMPROVED')
