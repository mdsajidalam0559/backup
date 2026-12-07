import sys,numpy as np
from opt import *
k=int(sys.argv[1]); tl=float(sys.argv[2]); seed=int(sys.argv[3])
rng=np.random.default_rng(seed)
Up,Wp=load_public(); Up=normalize(Up); R,B,C=Wp.shape
idx=np.argsort(-np.abs(Up),axis=2)[:,:,:k]
U=0.02*rng.standard_normal(Up.shape)
vals=rng.standard_normal(idx.shape)
np.put_along_axis(U,idx,vals,axis=2)
W=np.zeros((R,B,C)); W[:,:C,:]=np.eye(C)[None]*0.01; W+=0.001*rng.standard_normal(W.shape)
W=fitQ_sweeps(U,W,3)
print('start',1e3*err(factors(U,W),Ms),flush=True)
U,W,e,h=refine(U,W,tl,tag='supp')
print('FINAL supp',k,e,flush=True)
np.savez(f'/tmp/claude-1000/advisor3/supp_k{k}.npz',U=U,W=W)
