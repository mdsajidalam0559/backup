import sys,numpy as np,time
from opt import *
f=sys.argv[1]; rounds=int(sys.argv[2]); tl=float(sys.argv[3]); out=sys.argv[4]
d=np.load(f); U,W=d['U'],d['W']
print('start',1e3*err(factors(U,W),Ms),flush=True)
for k in range(rounds):
    W=fitQ_sweeps(U,W,2)
    U,W,e,h=refine(U,W,tl,tag=f'r{k}')
    print('ROUND',k,'exact',e,flush=True)
    np.savez(out,U=U,W=W)
