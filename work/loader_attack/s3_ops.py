import sys
from lib import *
from s3_dump import rk,mat
from collections import Counter
k=int(sys.argv[1]); o=np.load(f's3_dec_{k}.npz'); isw=(o['tgt']>=11)&(o['tgt']<46)
def split(t):
    G=mat(t); y=G[0,:]^G[0,0]; A=G[:,0]; R=G^y[None,:]^A[:,None]; return y,A,R
rows=Counter(); rr=Counter(); cache=[]
for n in np.nonzero(~isw)[0]:
    for t in (o['X'][n],o['Y'][n]): pass
    y,A,R=split(o['X'][n]&o['Y'][n])
    if R.any(): print('cache mixed',n,'rows',np.nonzero(R.any(0))[0],'rank',rk(R), 'low y', y)
for n in np.nonzero(isw)[0]:
    for t in (o['X'][n],o['Y'][n]):
        y,A,R=split(t); rows[tuple(np.nonzero(R.any(0))[0])]+=1; rr[rk(R)]+=1
print(rows); print(rr)
# partial block h=76 (l=0..2)
