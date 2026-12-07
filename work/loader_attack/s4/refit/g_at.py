"""g_at.py WORDS.npy(15,1219,5 or 1219x75) : metrics at public weights with given words (no restore)."""
import sys,os,numpy as np
p=sys.argv[1]; W=np.load(p)
if W.shape==(15,1219,5): W=W.transpose(1,0,2).reshape(1219,75)
np.save('/tmp/claude-1000/-home-sajid-Work-google-quantum-ai/34294d58-0a55-4c10-a2d8-6a86e66aa0bd/scratchpad/_w.npy',W); os.environ['WORDS']='/tmp/claude-1000/-home-sajid-Work-google-quantum-ai/34294d58-0a55-4c10-a2d8-6a86e66aa0bd/scratchpad/_w.npy'
sys.argv=['opt.py','0']
import opt
f0,g0,_=opt.fg_all(opt.x0); print(p,'f=%.9f g=%s  y.g=%.5f'%(f0,g0,0.18177*g0[0]+5.86518*g0[1]+5.48257*g0[2]))
