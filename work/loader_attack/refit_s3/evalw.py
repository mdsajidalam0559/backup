"""evalw.py CHAIN.pkl : metrics at public weights with the new words, KKT estimate, GN restore -> lambda."""
import sys,os,pickle,numpy as np
pk=sys.argv[1]; d=pickle.load(open(pk,'rb')); Wn=d['W']
aw=Wn.transpose(1,0,2).reshape(1219,75); np.save(pk+'.words.npy',aw); os.environ['WORDS']=pk+'.words.npy'
sys.argv=['opt.py','0']
import opt
from opt import fg_all,restore,x0,kkt_estimate
f0,g0,_=fg_all(x0); print('at public weights, new words: f=%.9f g=%s'%(f0,g0),flush=True)
x,f,g=restore(x0.copy(),iters=12); print('restored: f=%.9f g=%s feasible=%s'%(f,g,bool((g<=0).all())),flush=True)
REF=46.917982088
print('lambda rel change vs v10: %.3e (break-even per -1 Toffoli/pass: 1.51e-4)'%((f-REF)/REF))
np.savez(pk+'.restored.npz',x=x)
