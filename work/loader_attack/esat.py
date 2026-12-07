"""Last-level instance through pycryptosat.  esat.py K N tlimit [dead] [fix=beta,s,y,a] [threads=4]
fix=...: pin those variable groups of the first min(N, his) products / all beta to maoxin's values (diagnostic)."""
import sys,time,pickle,numpy as np,pycryptosat
from elevel import *
k=int(sys.argv[1]); Np=int(sys.argv[2]); tl=int(sys.argv[3]); opts=sys.argv[4:]
dead='dead' in opts; fix=[]; th=4
for o in opts:
    if o.startswith('fix='): fix=o[4:].split(',')
    if o.startswith('threads='): th=int(o[8:])
I=instance(k); nt=I['nt']; inE=I['inE']; e=len(I['Eb'])
idxA=[n for n in range(nt) if not inE[n]]; idxE=[n for n in range(nt) if inE[n]]
S=pycryptosat.Solver(threads=th,time_limit=tl); nv=[0]; ncl=[0]
def new(n=1):
    v=list(range(nv[0]+1,nv[0]+n+1)); nv[0]+=n; return v
def AND(u,v):
    t=new()[0]; S.add_clause([-t,u]); S.add_clause([-t,v]); S.add_clause([t,-u,-v]); return t
beta={n:new(e) for n in idxA}
s=[new(e) for _ in range(Np)]; y=[[new(13),new(13)] for _ in range(Np)]; a=[[new(75),new(75)] for _ in range(Np)]
sy=[[[[AND(s[n][i],y[n][j][l]) for l in range(13)] for i in range(e)] for j in range(2)] for n in range(Np)]
from collections import defaultdict
fr=defaultdict(list); free={}
if dead:
    DEAD=np.load('dead_stage.npy')[k]
    for w in range(5):
        Wd=np.zeros((5,25),np.uint8); Wd[np.arange(5),5*w+np.arange(5)]=1
        K=nullspace(np.vstack([Wd,I['Eb']]).T.copy())
        vecs=rowbasis((K[:,:5]@Wd)%2) if len(K) else np.zeros((0,25),np.uint8)
        for adr in np.nonzero(DEAD[:,w])[0]:
            l=adr%16; h=adr//16
            if l in (0,7,14) or h==0 or h>=76: continue
            for dvec in vecs:
                v=new()[0]; co=(I['Phi']@dvec)%2
                for i in np.nonzero(co)[0]: fr[(int(i),NRW.index(l)-1,h-1)].append(v)
                free[v]=(w,int(adr),dvec)
for i in range(e):
    for l in range(13):
        for h in range(75):
            lits=[beta[n][i] for n in idxA if I['P'][n][l,h]]
            for n in range(Np): lits+=[AND(sy[n][0][i][l],a[n][1][h]),AND(sy[n][1][i][l],a[n][0][h])]
            lits+=fr.get((i,l,h),[])
            S.add_xor_clause(lits,bool(I['TE'][i,l,h]))
def pin(v,b): S.add_clause([v if b else -v])
if 'beta' in fix:
    for n in idxA:
        for i in range(e): pin(beta[n][i],I['S'][n][i])
fixn=[int(o[5:]) for o in opts if o.startswith('fixn=')]; fixn=fixn[0] if fixn else Np
for j,n in enumerate(idxE[:min(Np,fixn)]):
    if 's' in fix:
        for i in range(e): pin(s[j][i],I['S'][n][i])
    if 'y' in fix:
        for q in range(2):
            for l in range(13): pin(y[j][q][l],I['Y'][n][q][l])
    if 'a' in fix:
        for q in range(2):
            for h in range(75): pin(a[j][q][h],I['A'][n][q][h])
print(f'k{k} N={Np} dead={len(free)} fix={fix} vars {nv[0]}; solving (limit {tl}s cpu)...',flush=True)
t=time.time(); sat,sol=S.solve(); print('result',sat,'wall %.0fs'%(time.time()-t),flush=True)
if sat:
    g=lambda vs:np.array([sol[v] for v in vs],np.uint8)
    out=dict(beta={n:g(beta[n]) for n in idxA},s=np.array([g(x) for x in s]),y=np.array([[g(q) for q in x] for x in y]),a=np.array([[g(q) for q in x] for x in a]),free={v:(free[v],sol[v]) for v in free})
    pickle.dump(out,open(f'esat_{k}_{Np}{"d" if dead else ""}.pkl','wb')); print('saved')
