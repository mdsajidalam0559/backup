import numpy as np
import rlib
from rlib import N
ctx=rlib.Ctx(need_ref=False)
Wp=ctx.public_words; A=len(Wp)
z=np.load(rlib.ROOT/'work/optlab_grow/runs/trim_8_129_44/stage_grown.npz')
U=z['U'].reshape(-1,N); U=U/np.linalg.norm(U,axis=1,keepdims=True)
Up=rlib.decode_np(Wp/128.0,ctx.edges)[N:]
c=np.abs((U*Up).sum(1)); print('row-aligned |cos| p1/p50/min', np.percentile(c,[1,50]), c.min())
th=rlib.gauge_fix(rlib.angles_from_vectors(U,ctx.edges),ctx.tree,rlib.helper_target(A)[N:])
x=th*128; d=((x-Wp[N:]+128)%256)-128
print('|128theta - public word| percentiles 50/90/99/99.9/max', np.percentile(np.abs(d),[50,90,99,99.9,100]))
print('fraction within 1 LSB', np.mean(np.abs(d)<1), ' within 0.5', np.mean(np.abs(d)<0.5))
dw=z['W']-ctx.public_w; print('w change rel', np.linalg.norm(dw)/np.linalg.norm(ctx.public_w))
