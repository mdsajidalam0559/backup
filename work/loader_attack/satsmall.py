"""Scaled-down random pair-span instance: random tensor T (e x m x d); find N products
T[i,l,h] = sum_n s_n[i] (y1_n[l] a2_n[h] + y2_n[l] a1_n[h]).  satsmall.py e m d N seed tlimit [planted]"""
import sys,time,numpy as np,pycryptosat
e,m,d,N,seed,tl=map(int,sys.argv[1:7]); planted=len(sys.argv)>7
rng=np.random.default_rng(seed)
if planted:
    s0=rng.integers(0,2,(N,e)); y0=rng.integers(0,2,(N,2,m)); a0=rng.integers(0,2,(N,2,d))
    T=(np.einsum('ni,nl,nh->ilh',s0,y0[:,0],a0[:,1])+np.einsum('ni,nl,nh->ilh',s0,y0[:,1],a0[:,0]))%2
else: T=rng.integers(0,2,(e,m,d))
S=pycryptosat.Solver(threads=4,time_limit=tl); nv=[0]
def new(n=1):
    v=list(range(nv[0]+1,nv[0]+n+1)); nv[0]+=n; return v
def AND(u,v):
    t=new()[0]; S.add_clause([-t,u]); S.add_clause([-t,v]); S.add_clause([t,-u,-v]); return t
s=[new(e) for _ in range(N)]; y=[[new(m),new(m)] for _ in range(N)]; a=[[new(d),new(d)] for _ in range(N)]
sy=[[[[AND(s[n][i],y[n][j][l]) for l in range(m)] for i in range(e)] for j in range(2)] for n in range(N)]
for i in range(e):
    for l in range(m):
        for h in range(d):
            lits=[]
            for n in range(N): lits+= [AND(sy[n][0][i][l],a[n][1][h]),AND(sy[n][1][i][l],a[n][0][h])]
            S.add_xor_clause(lits,bool(T[i,l,h]))
t=time.time(); sat,sol=S.solve()
print(f'e{e} m{m} d{d} N{N} seed{seed} planted={planted}: trivial {e*m/2:.1f} count-bound {d*e*m/(e-1+2*m-4+2*d):.1f} vars {nv[0]} -> {sat} in {time.time()-t:.1f}s',flush=True)
