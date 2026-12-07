import sys
from lib import *
from gf2 import Basis
from s3_dump import rk
from s3_q import nullspace,rowbasis
from s3_tab import tensor,NRW
k,h0,h1=map(int,sys.argv[1].split(":"))
W=np.load('table_words.npy'); d=np.load(f's3_parts_{k}.npz'); F=d['F']; Y=d['Y']
ob=[7*j+b for j in range(5) for b in range(1,6)]; Fo=F[:,ob]; Yn=Y[:,NRW][:,1:]
nt=int((Yn.reshape(-1,2,13).any(2).any(1)).sum())
C=tensor(k,W)[:,NRW,:][:,1:,:].reshape(-1,76).T
V1=np.array([np.kron(Fo[i//2],Yn[i]) for i in range(2*h1)])
for name,gen in (('C+pairs(phase A,B)',np.vstack([C,V1])),('pairs only (A,B)',V1),('C only',C)):
    Psi=nullspace(gen); P3=Psi.reshape(-1,25,13)
    Eb=rowbasis(Fo[h0:nt]); 
    R=np.tensordot(P3,Eb,axes=([1],[1]))%2   # (npsi,13,dimE)
    R=R.transpose(0,2,1).astype(np.uint8)      # npsi x dimE x 13
    print(name,': Psi dim',len(Psi),'restricted-to-E image dim',rk(R.reshape(len(Psi),-1)),'of',len(Eb)*13)
    hist={}
    Rb=rowbasis(R.reshape(len(Psi),-1)).reshape(-1,len(Eb),13)
    for m in range(1,1<<len(Eb)):
        c=np.array([(m>>i)&1 for i in range(len(Eb))],np.uint8)
        r=rk((np.tensordot(Rb,c,axes=([1],[0]))%2).astype(np.uint8)); hist[r]=hist.get(r,0)+1
    print('   rank(s^T Psi) histogram over all s in E:',sorted(hist.items()))
