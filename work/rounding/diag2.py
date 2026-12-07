import numpy as np, torch
import rlib
from rlib import N
torch.set_num_threads(2)
ctx=rlib.Ctx(need_ref=False)
W=ctx.public_words; A=len(W)
U=rlib.decode_np(W/128.0, ctx.edges)
th=rlib.gauge_fix(rlib.angles_from_vectors(U,ctx.edges),ctx.tree,rlib.helper_target(A))
x=th*128
d=((x-W+128)%256)-128
print('|x - public word| p50/p99/max', np.percentile(np.abs(d),[50,99,100]))
r=np.round(x).astype(int)%256
print('rounded == public', np.mean(r==W), ' cells differing', np.sum(r!=W))
bad=np.nonzero(r!=W)
print('examples (x, word):', list(zip(np.round(x[bad][:10],3), W[bad][:10])))
# how many public angles carry ~zero amplitude?
m=rlib.TorchModel(ctx,8,143,44)
R=rlib.decode_np(r/128.0,ctx.edges)
print('max |decode(rounded) - U| up to sign', np.abs(np.abs(R)-np.abs(U)).max())
w=ctx.public_w
print('err with rounded reconstruction', rlib.packed_err(R[N:].reshape(8,143,N), w, ctx.Ms, ctx.MM)*1e3)
