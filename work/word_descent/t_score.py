import time, numpy as np
from score import *
t=time.time()
S=Scorer('/home/sajid/Work/google_quantum_ai/work/v24/stage/dfthcsos/submission.npz')
print('init',time.time()-t,'base',S.base,'y',S.y,'kkt rel res',S.kkt_res)
print('L0',S.L0,S.parts0)
rng=np.random.default_rng(0)
for trial in range(4):
    a=int(rng.integers(0,1219)) if trial else 10
    s=int(rng.integers(0,75)); 
    if not S.live[a,s]: continue
    new=S.words[a].copy(); new[s]=(new[s]+2)%128
    t=time.time(); dL,parts=S.eval_move(a,new); t1=time.time()-t
    S2words=S.words.copy(); S2words[a]=new
    L0=S.L0; old=S.words.copy()
    S.apply(S2words); dfull=S.L0-L0; pf=S.parts0
    S.apply(old)
    print(a,s,'dL move',dL,'full',dfull,'time',t1, parts[2]-pf[2])
