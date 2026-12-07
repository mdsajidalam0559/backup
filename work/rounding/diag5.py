import numpy as np, torch
import rlib
from rlib import N
from decode import decode_batch
torch.set_num_threads(1)
ctx=rlib.Ctx(need_ref=False)
z=np.load(rlib.ROOT/'work/optlab_grow/runs/trim_8_129_44/stage_grown.npz'); w=z['W']; R,B,C=w.shape; A=N+R*B
U2=z['U'].reshape(-1,N); U2=U2/np.linalg.norm(U2,axis=1,keepdims=True)
Up=rlib.decode_np(ctx.public_words/128.0,ctx.edges)[N:]
print('row |cos| min', np.abs((U2*Up).sum(1)).min())
th=rlib.gauge_fix(rlib.angles_from_vectors(U2,ctx.edges),ctx.tree,rlib.helper_target(A)[N:])
m=rlib.TorchModel(ctx,R,B,C); W=torch.tensor(w)
pw=ctx.public_words[N:]
print('cont', m.err(torch.tensor(th),W)*1e3)
for k in [14,8,3,0]:
    cols=list(range(5*k,5*k+5))
    t2=th.copy(); t2[:,cols]=pw[:,cols]/128
    d=((th[:,cols]*128-pw[:,cols]+128)%256)-128
    print(f'batch {k}: public words -> {m.err(torch.tensor(t2),W)*1e3:.3f} mHa; |x-public| median {np.median(abs(d)):.2f}')
t2=pw/128.0
print('all public words, grown w', m.err(torch.tensor(t2),W)*1e3, ' public w', m.err(torch.tensor(t2),torch.tensor(ctx.public_w))*1e3)
