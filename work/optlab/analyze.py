import numpy as np
from lib import *
Ms,ev,V=load_M()
for name,(U,W) in [('public',load_public()),('adam8',load_adam('8_143_44')),('adam5',load_adam('5_143_70'))]:
    R,B,C=W.shape
    F=factors(U,W)
    print('=====',name,(R,B,C),'err mHa',1e3*err(F,Ms))
    U=normalize(U)
    A=amat(U)
    for r in range(R):
        Fr=F.reshape(P,R,C)[:,r,:]
        G=Fr@Fr.T if False else None
        s=np.linalg.svd(Fr,compute_uv=False)
        sa=np.linalg.svd(A[r],compute_uv=False)
        prof=(U[r]**2).mean(0)
        top=np.sort(prof)[::-1]
        # participation number of orbital profile
        pn=1/np.sum((prof/prof.sum())**2)
        # per-vector participation
        pv=np.median(1/np.sum(U[r]**4,axis=1))
        # energy captured in top eigvecs of M
        proj=np.linalg.norm(V[:,:50].T@Fr)**2/np.linalg.norm(Fr)**2
        print(f' g{r}: ||F_r||^2={np.sum(Fr**2):.3f} sv F_r top {s[:3].round(3)} min {s[-1]:.2e}; A cond {sa[0]/sa[-1]:.1e}; orb PN {pn:.1f}; vec PN med {pv:.1f}; frac in top50 {proj:.3f}; |w| max {np.abs(W[r]).max():.2f}')
