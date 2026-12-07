import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
from s5_common import *
k=int(sys.argv[1]); d=np.load(f'{H}/dec_{k}.npz')
isw=(d['tgt']>=11)&(d['tgt']<46)
fan=d['fan'][isw][:,OUT30]; X=d['X'][isw]; Y=d['Y'][isw]
print('fan rank',rk(fan), 'weights',fan.sum(1).mean())
ys=[]
for x,y in zip(X,Y):
    yx=lowpart(x); yy=lowpart(y); ys.append((yx,yy))
planes=[plane_key(a,b) for a,b in ys]
from collections import Counter
c=Counter(planes); print('distinct planes',len(c),'max mult',max(c.values()), 'degenerate(y dependent)', sum(1 for p in planes if p is None))
print(sorted(c.values(),reverse=True)[:30])
# span of all pair vectors
PV=[]
for (a,b),s in zip(ys,fan):
    PV.append(np.kron(s,a)); PV.append(np.kron(s,b))
print('pair vectors rank',rk(np.array(PV)),'of',len(PV))
T=mixed_tensor(k)
print('T shape',T.shape)
U=T.reshape(30*7,-1)
print('high unfolding rank',rk(U),'low unfolding rank',rk(T.transpose(1,0,2).reshape(7,-1)),'out rank',rk(T.reshape(30,-1)))
