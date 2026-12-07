"""min e2 alone over w from current point: how big is the feasible region?"""
import numpy as np, torch, time, sys
from scipy.optimize import minimize
import model as MM
torch.set_num_threads(6)
SRC='/home/sajid/Work/google_quantum_ai/work/v10/stage/dfthcsos/submission.npz'
m=MM.Model(SRC); w0=m.w0; W0=m.W0; R,B,C=w0.shape
def e2(x):
    wt=torch.tensor(x.reshape(R,B,C),requires_grad=True)
    F=torch.einsum('rbp,rbc->prc',m.A,wt).reshape(MM.P,-1)
    Rk=F@F.T-m.M; v=(Rk*Rk).sum(); v.backward()
    return v.item()*1e4, wt.grad.numpy().ravel()*1e4
t=time.time()
res=minimize(e2,w0.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=int(sys.argv[1]),maxcor=30,ftol=0,gtol=0,maxfun=10**6),
  callback=None)
print('e2 min', np.sqrt(res.fun/1e4), res.nit, time.time()-t, 'dist', np.linalg.norm(res.x-w0.ravel()), np.linalg.norm(w0))
np.save('w_e2min.npy',res.x.reshape(R,B,C))
print(m.metrics_np(res.x.reshape(R,B,C),W0))
