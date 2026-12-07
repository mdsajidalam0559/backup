import sys, hashlib, numpy as np
from lib import *
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
d=sys.argv[1]
fam=[load(k,d) for k in range(15)]
w,lay,t=recover_words_from_circuits(fam,num_vectors=NV,num_angles=75,shots_per_address=1,seed=1)
Wn=w.reshape(NV,15,5).transpose(1,0,2)
Ws=np.load('words_stage.npy'); DEAD=np.load('dead_stage.npy'); T=np.load('table_words.npy')
for k in range(15):
    h1=hashlib.sha256(open(f'{d}/angle_k_{k}.kmb','rb').read()).hexdigest()[:6]
    h0=hashlib.sha256(open(f'{STAGE}/angle_k_{k}.kmb','rb').read()).hexdigest()[:6]
    diff=(Wn[k]!=Ws[k]); 
    print(k, h0, h1, 'same' if h0==h1 else 'CHANGED', 'cells differ', diff.sum(), 'live differ', (diff&~DEAD[k]).sum())
z=np.load(f'{d}/submission.npz'); zs=np.load(f'{STAGE}/submission.npz')
for key in z.files:
    a=z[key]; b=zs[key]
    print(key, a.shape, 'identical' if a.shape==b.shape and np.array_equal(a,b) else 'DIFFERENT')
np.save('words_oz.npy',Wn)
