import sys
from lib import *
from s3_dump import rk,mat
from collections import Counter
k=int(sys.argv[1]); o=np.load(f's3_dec_{k}.npz'); isw=(o['tgt']>=11)&(o['tgt']<46)
NR=[l for l in range(16) if l not in(7,14)]
def split(t):
    G=mat(t); y=G[0,:]^G[0,0]; A=G[:,0]^G[0,0]; R=G^y[None,:]^G[:,:1]; return y,A,R[:,7],R[:,14]
idx=np.nonzero(isw)[0]; Y=[];A=[];H7=[];H14=[]
for n in idx:
    for t in (o['X'][n],o['Y'][n]):
        y,a,h7,h14=split(t); Y.append(y);A.append(a);H7.append(h7);H14.append(h14)
Y=np.array(Y);A=np.array(A);H7=np.array(H7);H14=np.array(H14)
print('rank Y all',rk(Y),'Y normal rows',rk(Y[:,NR]),'A',rk(A),'H7',rk(H7),'H14',rk(H14))
print('distinct A',len({a.tobytes() for a in A}),'of',len(A),'distinct Y(normal)',len({y.tobytes() for y in Y[:,NR]}),'zero Y',int((~Y[:,NR].any(1)).sum()),'zero A',int((~A.any(1)).sum()))
cA=Counter(a.tobytes() for a in A); print('A multiplicities',Counter(cA.values()))
cY=Counter(y.tobytes() for y in Y[:,NR]); print('Y multiplicities',Counter(cY.values()))
# prefix ranks of A in emission order (2 per product)
print('A prefix rank per product',[rk(A[:2*m]) for m in range(1,len(idx)+1)])
print('Y weights',np.bincount(Y[:,NR].sum(1)))
F=o['fan'][idx]
# pair-vector span: s (x) y over normal rows, s in 35 phys bits
V=np.array([np.kron(F[i//2],Y[i][NR]) for i in range(len(Y))])
print('rank of pair vectors s(x)y',rk(V),'of',len(V))
np.savez('s3_parts_%d.npz'%k,Y=Y,A=A,H7=H7,H14=H14,F=F)
