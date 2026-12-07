import numpy as np, torch, time
import rlib
from rlib import N
from decode import decode_batch
torch.set_num_threads(6)
ctx=rlib.Ctx(need_ref=False)
z=np.load(rlib.ROOT/'work/optlab_grow/runs/trim_8_129_44/stage_grown.npz'); w=z['W']; R,B,C=w.shape; A=N+R*B
U2=z['U'].reshape(-1,N); U2=U2/np.linalg.norm(U2,axis=1,keepdims=True)
th=rlib.gauge_fix(rlib.angles_from_vectors(U2,ctx.edges),ctx.tree,rlib.helper_target(A)[N:])
m=rlib.TorchModel(ctx,R,B,C)
k=14; cols=list(range(70,75))
h=m.gn_diag(torch.tensor(th),torch.tensor(w),cols)
tf=np.zeros((A,5)); tf[N:]=th[:,cols]; hf=np.zeros((A,5)); hf[N:]=h; act=np.zeros(A,bool); act[N:]=True
wk=decode_batch(tf,hf,act,rlib.helper_target(A)[:,cols],coded=True)[N:]
fixed=np.zeros_like(th,bool); fixed[:,cols]=True; th[:,cols]=wk/128
t=time.time()
for it in range(6):
    th,w,e,n=rlib.lbfgs(m,th,th,~fixed,w,150)
    print(f'reopt chunk {it}: {e*1e3:.4f} mHa ({n} evals, {time.time()-t:.0f}s)', flush=True)
