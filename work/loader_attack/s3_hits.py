"""hit pattern: for each product in emission order, how many of its 2 pair vectors lie in C + span(previous pairs)."""
import sys
from lib import *
from gf2 import Basis
from s3_tab import tensor,NRW
def bits(t): return int.from_bytes(np.packbits(np.asarray(t)[::-1].astype(np.uint8)).tobytes(),'big')
for k in map(int,sys.argv[1:]):
    W=np.load('table_words.npy'); d=np.load(f's3_parts_{k}.npz'); F=d['F']; Y=d['Y']
    ob=[7*j+b for j in range(5) for b in range(1,6)]
    T=tensor(k,W)[:,NRW,:]; T=T[:,1:,:]^0   # relative to l=0 already (mixed part) -> rows 1..13 of normal
    C=T.reshape(-1,76).T    # 76 vectors in F^(25*13)
    B=Basis(); dimC=sum(B.add(bits(c),0) for c in C)
    Yn=Y[:,NRW][:,1:]; hits=[]; 
    for n in range(len(F)):
        h=0
        for j in (0,1):
            v=np.kron(F[n][ob],Yn[2*n+j])
            if not v.any(): h+=0; continue
            if not B.add(bits(v),0): h+=1
        hits.append(h)
    print(k,'dim C',dimC,'total hits',sum(hits),'final dim',len(B.piv))
    print(''.join(map(str,hits)))
