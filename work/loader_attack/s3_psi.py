import sys
from lib import *
from s3_dump import rk
from s3_q import nullspace,rowbasis
k=int(sys.argv[1]); d=np.load(f's3_parts_{k}.npz'); F=d['F']; Y=d['Y']; NR=[l for l in range(16) if l not in(7,14)]
Yn=Y[:,NR][:,1:]; N=len(F)
# effective outputs: bits 1..5 of each word (25), 
ob=[7*j+b for j in range(5) for b in range(1,6)]
Fe=F[:,ob]; print('rank Fe',rk(Fe), 'zero cols',[ob[i] for i in range(25) if not Fe[:,i].any()])
V=np.array([np.kron(Fe[i//2],Yn[i]) for i in range(2*N)])
Psi=nullspace(V)   # functionals on F^25 (x) F^13 killing all pairs
print('Psi dim',len(Psi),'(includes 13 per dependent output)')
P3=Psi.reshape(-1,25,13)
# support profile: dim of Psi supported on outputs >= o  (suffix) and <= o (prefix)
for name,sel in (('suffix',lambda o: list(range(o,25))),('prefix',lambda o: list(range(0,o+1)))):
    res=[]
    for o in range(25):
        keep=sel(o); other=[x for x in range(25) if x not in keep]
        # functionals in Psi vanishing on 'other' rows
        Mo=P3[:,other,:].reshape(len(Psi),-1)
        res.append(len(Psi)-rk(Mo) if len(other) else len(Psi))
    print(name,res)
# per output row-space dimension of Psi (Z_o)
print('row dims',[rk(P3[:,o,:]) for o in range(25)])
