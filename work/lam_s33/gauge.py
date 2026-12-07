"""Gauge search: w_r -> w_r O, W_r -> O^T W_r leaves e1,e2,gap invariant; Lambda2 = .25 sum_c ||M_r[:,c]||_1^2 with M_r=[w_r; wB_r]."""
import numpy as np, sys
z=np.load('/home/sajid/Work/google_quantum_ai/work/v10/stage/dfthcsos/submission.npz')
for k in z.files: print(k, z[k].shape, z[k].dtype)
w=z['W'].astype(float); wB=z['H2_I'].astype(float)
R,B,C=w.shape
M=np.concatenate([w, wB[:,None,:]],axis=1)  # R,B+1,C
l1=np.abs(M).sum(1)
print('Lam2', 0.25*(l1**2).sum(), 'per r', 0.25*(l1**2).sum(1))
print('zeros in w', (w==0).mean(), 'small<1e-6', (np.abs(w)<1e-6).mean(), 'wB zeros', (wB==0).sum(), wB.size)
print('col l1 min/max', l1.min(), l1.max())
th=np.linspace(-np.pi/2,np.pi/2,2001)[:-1]
c,s=np.cos(th),np.sin(th)
tot=0
for r in range(R):
    best=[]
    for i in range(C):
        for j in range(i+1,C):
            a,b=M[r,:,i],M[r,:,j]
            f=(np.abs(np.outer(a,c)+np.outer(b,s)).sum(0))**2+(np.abs(-np.outer(a,s)+np.outer(b,c)).sum(0))**2
            f0=l1[r,i]**2+l1[r,j]**2
            k=f.argmin()
            best.append((0.25*(f[k]-f0),i,j,th[k]))
    best.sort()
    print(r, best[:3], flush=True)
