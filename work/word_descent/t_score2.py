import time, numpy as np
from score import *
S=Scorer('/home/sajid/Work/google_quantum_ai/work/v24/stage/dfthcsos/submission.npz')
rng=np.random.default_rng(1)
addrs=[];rows=[];ref=[]
for i in range(12):
    a=int(rng.integers(0,1219)); s=int(rng.integers(0,75))
    new=S.words[a].copy(); new[s]=(new[s]+4)%128
    addrs.append(a); rows.append(new); ref.append(S.eval_move(a,new)[0])
t=time.time(); out=eval_batch(S,np.array(addrs),np.array(rows)); print(time.time()-t)
print(np.max(np.abs(out-np.array(ref))), np.abs(np.array(ref)).max())
# timing on 3000
A=rng.integers(76,1219,3000); R=S.words[A].copy(); R[np.arange(3000),rng.integers(0,75,3000)]+=2; R%=128
t=time.time(); out=eval_batch(S,A,R); print('3000 cands',time.time()-t)
