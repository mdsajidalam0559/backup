import numpy as np, torch, time
import rlib, gptq
from rlib import N
torch.set_num_threads(6)
ctx=rlib.Ctx(need_ref=False)
z=np.load(rlib.ROOT/'runs/kaggle_trim_a/trim_8_129_44/stage_grown.npz'); w=z['W']; R,B,C=w.shape; A=N+R*B
U2=z['U'].reshape(-1,N); U2=U2/np.linalg.norm(U2,axis=1,keepdims=True)
th=rlib.gauge_fix(rlib.angles_from_vectors(U2,ctx.edges),ctx.tree,rlib.helper_target(A)[N:])
m=rlib.TorchModel(ctx,R,B,C)
print('err', m.err(torch.tensor(th),torch.tensor(w))*1e3)
t=time.time(); H=gptq.row_hessians(th,w,ctx.edges); print('H time', time.time()-t)
hd=m.gn_diag(torch.tensor(th),torch.tensor(w),[70,74,3])
print('diag compare', np.abs(np.diagonal(H,axis1=1,axis2=2)[:,[70,74,3]]-hd).max(), hd.max())
