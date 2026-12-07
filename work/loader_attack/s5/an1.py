import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
H='/home/sajid/Work/google_quantum_ai/work/loader_attack/s5'
W=np.load(f'{H}/../s4/table_words15.npy')
k=int(sys.argv[1]); z=np.load(f'{H}/x_{k}.npz')
A=np.arange(2048)
init=np.zeros((35,2048),bool)
if k>0:
    for j,f in enumerate([lambda a:a&1&(a>>1),lambda a:a&1&(a>>2),lambda a:(a>>1)&(a>>2)&1,lambda a:a&1&(a>>3),lambda a:(a>>1)&1&(a>>3)]):
        init[j*7+6]=f(A)&1
Dk=W[k]^(W[k-1] if k else 0)
out=z['out']^init
ok=all(((Dk[:,j]>>b)&1).astype(bool).tolist()==out[j*7+b,:NV].tolist() for j in range(5) for b in range(7))
print('outputs match Dk on table addrs:',ok)
def supp(tt):
    m=np.nonzero(anf(tt))[0]; s=0
    for x in m: s|=int(x)
    return ''.join(str(i%10) if s>>i&1 else '.' for i in range(11)), len(m), max([bin(int(x)).count('1') for x in m],default=0)
for n,(t,c1,c2,X,Y,p) in enumerate(zip(z['tgt'],z['c1'],z['c2'],z['X'],z['Y'],z['pos'])):
    tg='W%d.%d'%((t-11)//7,(t-11)%7) if 11<=t<46 else 'q%d'%t
    print(n,p,tg,'q%d q%d'%(c1,c2),'x:',supp(X),'y:',supp(Y),'p:',supp(X&Y))
