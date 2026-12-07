import sys
from lib import *
from s3_dump import rk
from s3_q import nullspace,rowbasis
for arg in sys.argv[1:]:
    k,h0=map(int,arg.split(':'))
    d=np.load(f's3_parts_{k}.npz'); F=d['F']; Y=d['Y']; NR=[l for l in range(16) if l not in(7,14)]
    Yn=Y[:,NR][:,1:]; nt=int((Yn.reshape(-1,2,13).any(2).any(1)).sum()); N=len(F)
    ob=[7*j+b for j in range(5) for b in range(1,6)]; Fo=F[:,ob]
    R=rk(Fo); E=rk(Fo[h0:nt]); print(k,'nontail',nt,'out rank',R,'dim E (span s of hit products)',E, 'tail s rank',rk(Fo[nt:]),'E+tail',rk(Fo[h0:]))
    Phi=nullspace(Fo[h0:nt]); N0=nullspace(Fo); 
    G=(Fo@Phi.T)%2; G=G.astype(np.uint8); q=rk(G)
    V=np.array([np.kron(G[i//2],Yn[i]) for i in range(2*h0)])
    pr=[rk(V[:2*m]) for m in range(1,h0+1)]
    print('  quotient outputs',q,'space',q*13,'phase-1 pair rank in quotient',pr[-1]); print('  prefix',pr)
    # within E: restricted Psi dim
    ph=[rk(Fo[m:nt]) for m in range(h0,nt)]; print('  suffix s-rank within hit block',ph)
