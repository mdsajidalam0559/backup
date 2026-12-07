"""Session 4: joint rows-7/14 re-solve for a run of v15 wired loaders with some word products dropped.
Bilinear operand model linearized: per (product, row) one 'side' gets its full coefficient vector free, the other
only its constant (cross terms then lie in span(1,K) and are absorbed by the free per-output mu).
usage (lib):  build(run, drop, sides) -> System;  see __main__."""
import sys,os,time,pickle
sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack'); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from rows4 import *
DEAD=np.load(f'{HERE}/dead15.npy'); T15=np.load(f'{HERE}/table_words15.npy')
RHO=(7,14)
def ib(v):  # bool vector -> int bitset
    return int.from_bytes(np.packbits(np.asarray(v,np.uint8)[::-1]).tobytes(),'big')
def coeffs(Kt,d):
    """solve c.Kt = d over GF(2) (Kt rows independent)"""
    from itertools import product
    n=len(Kt)
    # brute force small (n<=6)
    for bits in range(1<<n):
        c=np.array([(bits>>i)&1 for i in range(n)],np.uint8)
        if ((c@Kt)%2==d).all(): return c
    raise ValueError('not in span')
class Loader:
    def __init__(s,k,drop=()):
        s.k=k; m=model(k); s.m=m
        s.Kt={ri:np.vstack([np.ones((1,76),np.uint8),np.array(m['K'][rho],np.uint8)]) for ri,rho in enumerate(RHO)}
        o=m['o']; s.N=len(m['W'])
        s.keep=[i for i in range(s.N) if i not in set(drop)]; s.drop=list(drop)
        s.X1=m['X0'][:,0].astype(np.uint8); s.X2=m['X0'][:,1].astype(np.uint8)
        s.al={}; s.be={}
        for i,n in enumerate(m['W']):
            for ri,rho in enumerate(RHO):
                G1=grid(o['X'][n])[:76]; G2=grid(o['Y'][n])[:76]
                s.al[i,ri]=coeffs(s.Kt[ri],G1[:,rho]^G1[:,0]); s.be[i,ri]=coeffs(s.Kt[ri],G2[:,rho]^G2[:,0])
        s.F=m['F']   # N x 25
    def contrib(s,i,ri,al,be):
        Kt=s.Kt[ri]; c1=(al@Kt)%2; c2=(be@Kt)%2
        return (c1&s.X2[i])^(c2&s.X1[i])^(c1&c2)
    def lhs(s,W,o,ri):
        k=s.k; Dk=W[k]^(W[k-1] if k else 0); w=o//5; b=o%5+1
        g=grid((Dk[:,w]>>b)&1)[:76]; return g[:,RHO[ri]]^g[:,0]
    def residual(s,W,al=None,be=None):
        """exact residual per (o,ri) modulo span(Kt): returns number of (o,ri) not in span"""
        al=al or s.al; be=be or s.be; bad=0
        for ri in range(2):
            Kt=s.Kt[ri]
            for o in range(25):
                r=s.lhs(W,o,ri).copy()
                for i in s.keep:
                    if s.F[i,o]: r^=s.contrib(i,ri,al[i,ri],be[i,ri])
                if rk(np.vstack([Kt,r[None]]))>rk(Kt): bad+=1
        return bad
class System:
    def __init__(s,run,drop,rng,sides=None):
        s.L={k:Loader(k,drop.get(k,())) for k in run}; s.run=run
        off=0; s.var={}
        s.sides={}
        for k,Ld in s.L.items():
            for i in Ld.keep:
                for ri in range(2):
                    sd=(sides or {}).get((k,i,ri), int(rng.integers(0,2)))
                    s.sides[k,i,ri]=sd
                    nK=len(Ld.Kt[ri])
                    for j in range(nK):
                        if sd==0 or j==0: s.var[('a',k,i,ri,j)]=off; off+=1
                        if sd==1 or j==0: s.var[('b',k,i,ri,j)]=off; off+=1
            for o in range(25):
                for ri in range(2):
                    for j in range(len(Ld.Kt[ri])): s.var[('mu',k,o,ri,j)]=off; off+=1
        s.ch=[b for b in run if b==14 or (b+1) in run]
        s.uvar={}
        for b in s.ch:
            for w in range(5):
                for ri in range(2):
                    for h in range(76):
                        for bit in range(5): s.uvar[(b,w,ri,h,bit)]=off; off+=1
        s.nvar=off
        # equations
        s.eqs=[]
        for k,Ld in s.L.items():
            W=T15
            for ri in range(2):
                Kt=Ld.Kt[ri]; nK=len(Kt)
                for o in range(25):
                    cols=[]   # list of (varidx, 76-vector)
                    r=Ld.lhs(W,o,ri).copy()
                    for i in Ld.keep:
                        if not Ld.F[i,o]: continue
                        al=Ld.al[i,ri]; be=Ld.be[i,ri]
                        r^=Ld.contrib(i,ri,al,be)
                        c1=(al@Kt)%2; c2=(be@Kt)%2
                        for j in range(nK):
                            if ('a',k,i,ri,j) in s.var: cols.append((s.var['a',k,i,ri,j], Kt[j]&(Ld.X2[i]^c2)))
                            if ('b',k,i,ri,j) in s.var: cols.append((s.var['b',k,i,ri,j], Kt[j]&(Ld.X1[i]^c1)))
                    for j in range(nK): cols.append((s.var['mu',k,o,ri,j],Kt[j]))
                    w=o//5; bit=o%5
                    for h in range(76):
                        row=0
                        for vi,vec in cols:
                            if vec[h]: row^=1<<vi
                        for b in (k,k-1):
                            if (b,w,ri,h,bit) in s.uvar: row^=1<<s.uvar[(b,w,ri,h,bit)]
                        s.eqs.append((row,int(r[h]),(k,o,ri,h)))
class Elim:
    def __init__(s): s.piv={}
    def red(s,v,b):
        piv=s.piv
        while v:
            p=v.bit_length()-1
            if p in piv:
                pv,pb=piv[p]; v^=pv; b^=pb
            else: return v,b
        return 0,b
    def add(s,v,b):
        v,b=s.red(v,b)
        if v: s.piv[v.bit_length()-1]=(v,b); return True
        return b==0
    def solve(s):
        x=0
        for p in sorted(s.piv):
            v,b=s.piv[p]; rest=v^(1<<p)
            if (bin(rest&x).count('1')+b)&1: x|=1<<p
        return x
def bitcost():
    """per (batch,address,word,bit idx 0..4) price; inf for one-body."""
    p=os.path.join(HERE,'sens15.npz'); p2=os.path.join(HERE,'sens2_15.npz')
    if os.path.exists(p) and os.path.exists(p2):
        s=np.load(p); s2=np.load(p2); Y=s['y']
        lin=s['cost'][0]+np.tensordot(Y,s['cost'][1:],axes=(0,0)); quad=Y[0]*s2['q1']+Y[1]*s2['q2']
        w=np.abs(lin)+quad
    else:
        print('WARNING: no sens15 -> parent amplitude proxy'); w=np.ones((1219,75,5))
    w=w.copy(); w[:76]=1e9
    return w.reshape(1219,15,5,5).transpose(1,0,2,3)
def run_solve(S, verbose=True, extra_free=()):
    E=Elim(); t0=time.time()
    for row,rhs,key in S.eqs:
        if not E.add(row,rhs):
            return None, 'loader equations inconsistent with all cells free'
    BW=bitcost(); cons=[]
    for (b,w,ri,h,bit),idx in S.uvar.items():
        a=h*16+RHO[ri]
        if DEAD[b][a,w] or (b,w,ri,h,bit) in extra_free: continue
        cons.append((BW[b][a,w,bit],(b,w,ri,h,bit),idx))
    cons.sort(key=lambda t:-t[0]); rej=[]
    for cst,key,idx in cons:
        if not E.add(1<<idx,0): rej.append((key,cst))
    x=E.solve()
    for row,rhs,key in S.eqs: assert bin(row&x).count('1')&1==rhs
    return dict(x=x,rej=rej,rank=len(E.piv)), 'ok'
def apply(S,x):
    Wn=T15.copy()
    for (b,w,ri,h,bit),idx in S.uvar.items():
        if x>>idx&1:
            a=h*16+RHO[ri]; Wn[b][a,w]^=(1<<(bit+1))|((1<<6) if bit==4 else 0)
    al={}; be={}
    for k,Ld in S.L.items():
        A={};B={}
        for i in Ld.keep:
            for ri in range(2):
                nK=len(Ld.Kt[ri]); a=Ld.al[i,ri].copy(); bb=Ld.be[i,ri].copy()
                for j in range(nK):
                    if ('a',k,i,ri,j) in S.var and x>>S.var['a',k,i,ri,j]&1: a[j]^=1
                    if ('b',k,i,ri,j) in S.var and x>>S.var['b',k,i,ri,j]&1: bb[j]^=1
                A[i,ri]=a; B[i,ri]=bb
        al[k]=A; be[k]=B
    return Wn,al,be
if __name__=='__main__':
    # usage: chain4.py OUT seed k[:i,j,...] ...   (drop listed word-product indices, or 'tail' = all tail, 'nd' = non-defect tail)
    out=sys.argv[1]; seed=int(sys.argv[2]); rng=np.random.default_rng(seed)
    run=[];drop={}
    for a in sys.argv[3:]:
        k,_,d=a.partition(':'); k=int(k); run.append(k)
        if d:
            m=model(k); tl=list(np.nonzero(m['tail'])[0])
            if d=='tail': drop[k]=tl
            elif d=='nd':
                St,dt,v,L=tail_space(k,m,0); drop[k]=[t for t,x in zip(tl,dt[:,0]) if x==0]
            else: drop[k]=[int(x) for x in d.split(',')]
    t0=time.time(); S=System(run,drop,rng); print('run',run,'drop',drop,'vars',S.nvar,'eqs',len(S.eqs),'u',len(S.uvar),round(time.time()-t0,1),flush=True)
    res,msg=run_solve(S); print(msg,round(time.time()-t0,1),flush=True)
    if res is None: sys.exit()
    Wn,al,be=apply(S,res['x'])
    for k,Ld in S.L.items():
        print(' loader',k,'exact residual (o,ri) outside span:',Ld.residual(Wn,al[k],be[k]))
    for b in S.ch:
        ch=(Wn[b]!=T15[b]); live=ch&~DEAD[b]
        print(f' batch {b}: changed words {int(ch.sum())} (dead {int((ch&DEAD[b]).sum())}, live {int(live.sum())}); rejected live bits {sum(1 for r in res["rej"] if r[0][0]==b)} sum price {sum(r[1] for r in res["rej"] if r[0][0]==b):.4g}')
    pickle.dump(dict(run=run,drop=drop,sides=S.sides,x=res['x'],rej=res['rej'],W=Wn,al=al,be=be),open(out+'.pkl','wb'))
