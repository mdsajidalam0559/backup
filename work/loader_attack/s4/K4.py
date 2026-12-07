import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from rows4 import *
for k in map(int,sys.argv[1:]):
    m=model(k); o=m['o']; isw=m['isw']; P=o['X']&o['Y']
    for rho in (7,14):
        Kr=np.array(m['K'][rho]); one=np.ones((1,76),np.uint8); Kt=np.vstack([one,Kr])
        prods=np.array([Kt[i]&Kt[j] for i in range(len(Kt)) for j in range(i+1)])
        print(k,'row',rho,'items',len(Kr),'dim',rk(Kt),'closure dim',rk(prods),'weights',Kr.sum(1).tolist(),'overlaps',[int((Kr[i]&Kr[j]).sum()) for i in range(len(Kr)) for j in range(i)])
    # high cache: dims
    hi=[grid(P[n])[:,0] for n in np.nonzero(~isw)[0] if (grid(P[n])==grid(P[n])[:,:1]).all()]
    a=np.arange(77); B=np.array([np.ones(77,np.uint8)]+[((a>>i)&1).astype(np.uint8) for i in range(7)]+hi)
    print('  hi cache items',len(hi),'rank with 1+7 bits',rk(B), 'rank of 76 rows', rk(B[:,:76]))
