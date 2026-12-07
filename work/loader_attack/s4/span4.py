import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from rows4 import *
def insp(M,v):
    return rk(np.vstack([M,v[None]]))==rk(M)
for k in map(int,sys.argv[1:]):
    m=model(k); o=m['o']; X=o['X']; Y=o['Y']; bad=0; nz=0
    for rho in (7,14):
        Kt=np.vstack([np.ones((1,76),np.uint8),np.array(m['K'][rho])])
        for n in m['W']:
            for t in (X[n],Y[n]):
                G=grid(t)[:76]; d=G[:,rho]^G[:,0]
                if not insp(Kt,d): bad+=1
                if d.any(): nz+=1
    # also tail operand normal-row check and cache items usage in later operands
    print(k,'operand row deviations outside span(1,K):',bad,'nonzero devs',nz)
