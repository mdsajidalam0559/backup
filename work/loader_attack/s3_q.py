import sys
from lib import *
from s3_dump import rk
def nullspace(M):
    """basis of {x: M x = 0} over GF(2); M (m x n)"""
    M=M.copy()%2; m,n=M.shape; piv=[]; r=0
    for c in range(n):
        p=np.nonzero(M[r:,c])[0]
        if len(p)==0: continue
        p=r+p[0]; M[[r,p]]=M[[p,r]]; i=np.nonzero(M[:,c])[0]; i=i[i!=r]; M[i]^=M[r]; piv.append(c); r+=1
        if r==m: break
    free=[c for c in range(n) if c not in piv]; N=np.zeros((len(free),n),np.uint8)
    for j,f in enumerate(free):
        N[j,f]=1
        for i,c in enumerate(piv): N[j,c]=M[i,f]
    return N
def rowbasis(M):
    M=M.copy()%2; r=0
    for c in range(M.shape[1]):
        p=np.nonzero(M[r:,c])[0]
        if len(p)==0: continue
        p=r+p[0]; M[[r,p]]=M[[p,r]]; i=np.nonzero(M[:,c])[0]; i=i[i!=r]; M[i]^=M[r]; r+=1
        if r==M.shape[0]: break
    return M[:r]
if __name__=='__main__':
    k=int(sys.argv[1]); cuts=[int(x) for x in sys.argv[2:]]
    d=np.load(f's3_parts_{k}.npz'); F=d['F']; Y=d['Y']; NR=[l for l in range(16) if l not in(7,14)]
    Yn=Y[:,NR][:,1:]  # 13 dims (relative to l=0)
    N=len(F)
    prev=np.zeros((0,35),np.uint8)
    for c in cuts+[N]:
        # functionals killing suffix F[c:]
        Phi=nullspace(F[c:]) if c<N else np.eye(35,dtype=np.uint8)
        # restrict to functionals nontrivial on span F: reduce modulo nullspace(F)
        N0=nullspace(F); 
        q=rk(np.vstack([N0,Phi]))-len(N0)
        G=(F@Phi.T)%2   # N x dim
        G=rowbasis(G.T).T if False else G
        # quotient pair vectors
        V=np.array([np.kron(G[i//2],Yn[i]) for i in range(2*N)])
        pr=[rk(V[:2*m]) for m in range(1,N+1)]
        full=rk(G)*13
        sat=next((m+1 for m,x in enumerate(pr) if x==pr[-1]),None)
        print(f'cut {c}: functionals dim {q}, quotient pair space {full}, final pair rank {pr[-1]}, saturates at product {sat}; rank at cut {pr[c-1]}')
        print('   prefix pair rank:',pr[:c+3])
