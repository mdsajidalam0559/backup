import sys
from lib import *
from s3_dump import rk
from s3_q import nullspace,rowbasis
from s3_tab import tensor,NRW
k,h0=map(int,sys.argv[1].split(':'))
W=np.load('table_words.npy'); d=np.load(f's3_parts_{k}.npz'); F=d['F']; Y=d['Y']
ob=[7*j+b for j in range(5) for b in range(1,6)]; Fo=F[:,ob]; Yn=Y[:,NRW][:,1:]
nt=int((Yn.reshape(-1,2,13).any(2).any(1)).sum())
C=tensor(k,W)[:,NRW,:][:,1:,:].reshape(-1,76).T
def psi(m): 
    V1=np.array([np.kron(Fo[i//2],Yn[i]) for i in range(2*m)]); return nullspace(np.vstack([C,V1])).reshape(-1,25,13)
P=psi(h0)
r=[rk((np.tensordot(P,Fo[n],axes=([1],[0]))%2).astype(np.uint8)) for n in range(nt)]
print('rank s^T Psi_1 per product',r)
# rank just before each product is emitted (Psi_n)
rr=[]
for n in range(0,nt):
    Pn=psi(n); rr.append((len(Pn),rk((np.tensordot(Pn,Fo[n],axes=([1],[0]))%2).astype(np.uint8))))
print('(dim Psi_n, rank s_n^T Psi_n) just before emission:',rr)
