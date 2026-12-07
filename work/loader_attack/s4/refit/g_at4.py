"""g_at4.py WORDS.npy : metrics at v15 public weights with given words; prints df + y.g (v15 KKT y)."""
import sys,os,numpy as np
p=sys.argv[1]; W=np.load(p)
if W.shape==(15,1219,5): W=W.transpose(1,0,2).reshape(1219,75)
tmp='/tmp/claude-1000/-home-sajid-Work-google-quantum-ai/34294d58-0a55-4c10-a2d8-6a86e66aa0bd/scratchpad/_w4.npy'
np.save(tmp,W); os.environ['WORDS']=tmp
sys.argv=['opt.py','0']
import opt
Y=np.array([0.06401507,4.28471158,5.62271533]); F0=46.91432090768221
f0,g0,_=opt.fg_all(opt.x0); print(p,'f=%.9f df=%.3e g=%s  df+y.g=%.5f (break-even per -1/pass 0.0071)'%(f0,f0-F0,g0,f0-F0+Y@np.maximum(g0,-1e9)))
