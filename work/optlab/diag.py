import numpy as np
from lib import *
Ms,ev,V=load_M()
d=np.where(iu[0]==iu[1])[0]
print('||M||',np.linalg.norm(Ms),' diag-diag block',np.linalg.norm(Ms[np.ix_(d,d)]))
for k in [0,1,5,20,50,100,200,300]:
    v=np.sort(V[:,k]**2)[::-1]; n90=np.searchsorted(np.cumsum(v),0.9)+1
    print(f'eig {k} lam {ev[k]:.4f} diag frac {np.sum(V[d,k]**2):.3f} n90 {n90}')
U,W=load_public(); U=normalize(U); A=amat(U)
Qa,_=np.linalg.qr(A[0].T)
for K in [10,44,100,290]:
    L=V[:,:K]*np.sqrt(ev[:K]); print('public g0 captures frac of top',K, np.linalg.norm(Qa.T@L)**2/np.linalg.norm(L)**2)
