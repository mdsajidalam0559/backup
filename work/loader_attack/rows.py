"""Session 3: rows-7/14 linear system of a wired v10 loader.
model(k) extracts: classes, per-product operand X(h)=x(h,l=0), c bits, fan-outs; verify() checks maoxin's solution;
solve(k, r, ...) : fixed tail fan-out space, free cells -> consistent?"""
import sys
from lib import *
from gf2 import Basis
D10=f"{ROOT}/work/v10/stage/dfthcsos"
OB=[7*j+b for j in range(5) for b in range(1,6)]
def grid(t):
    g=np.zeros(1232,np.uint8); g[:NV]=t; return g.reshape(77,16)
def model(k):
    o=np.load(f's3_dec_{k}.npz'); tgt=o['tgt']; isw=(tgt>=11)&(tgt<46)
    X=o['X']; Y=o['Y']; fan=o['fan']
    cls={}
    for rho in (7,14): cls[rho]=np.zeros(76,int)
    cnt={7:0,14:0}
    for n in np.nonzero(~isw)[0]:
        G=grid(X[n]&Y[n])[:76]
        for rho in (7,14):
            col=G[:,rho]; others=np.delete(G,rho,1)
            if col.any() and not others.any():
                cnt[rho]+=1; assert not cls[rho][col==1].any(); cls[rho][col==1]=cnt[rho]
    assert cnt=={7:4,14:4},cnt
    W=np.nonzero(isw)[0]
    X0=np.array([[grid(X[n])[:76,0],grid(Y[n])[:76,0]] for n in W])      # N x 2 x 76
    c=np.zeros((len(W),2,2,5),np.uint8); ok=True
    yn=np.zeros((len(W),2),bool)
    for i,n in enumerate(W):
        for a,t in enumerate((X[n],Y[n])):
            G=grid(t)[:76]
            yn[i,a]=(np.delete(G[0],[7,14])!=G[0,0]).any()
            for ri,rho in enumerate((7,14)):
                d=G[:,rho]^G[:,0]
                for j in range(5):
                    v=d[cls[rho]==j]
                    if not (v==v[0]).all(): ok=False
                    c[i,a,ri,j]=v[0]
    tail=~yn.any(1)
    Dm=np.array([[grid((o['D'][:,j]>>b)&1) for b in range(7)] for j in range(5)]).reshape(35,77,16)
    return dict(cls=cls,X0=X0,c=c,F=fan[W][:,OB],tail=tail,D=Dm[OB],ok=ok,W=W,Dw=o['D'])
def bits(t): return int.from_bytes(np.packbits(np.asarray(t)[::-1].astype(np.uint8)).tobytes(),'big')
def verify(k):
    m=model(k); X0=m['X0']; c=m['c']; F=m['F']; cls=m['cls']; D=m['D']
    print(k,'operand rows constant per class:',m['ok'],'tail',int(m['tail'].sum()),'nontail',int((~m['tail']).sum()))
    bad=0
    for ri,rho in enumerate((7,14)):
        cl=cls[rho]
        for o in range(25):
            lhs=D[o][:76,rho]^D[o][:76,0]
            for n in np.nonzero(F[:,o])[0]:
                c1=c[n,0,ri][cl]; c2=c[n,1,ri][cl]
                lhs=lhs^(c1&X0[n,1])^(c2&X0[n,0])^(c1&c2)
            for j in range(5):
                v=lhs[cl==j]
                if not (v==v[0]).all(): bad+=1
    print('  row equations violated (o,rho,class):',bad,'of',25*2*5)
    return m

def system(m, S, free=None):
    """Linear system for fixed tail fan-out vectors S (r x 25). Unknowns: c bits of non-tail products
    (n,a,ri,j), mu (o,ri,j), tail g (t,ri,h).  Returns list of (cellkey, [(row_int, rhs)...]) grouped per
    (word, ri, h) cell and unknown count."""
    X0=m['X0']; F=m['F']; cls=m['cls']; D=m['D']; nt=np.nonzero(~m['tail'])[0]
    N=len(nt); r=len(S)
    def ic(i,a,ri,j): return ((i*2+a)*2+ri)*5+j
    nc=N*20
    def imu(o,ri,j): return nc+(o*2+ri)*5+j
    nmu=250
    def ig(t,ri,h): return nc+nmu+(t*2+ri)*76+h
    nu=nc+nmu+r*152
    cells={}
    for ri,rho in enumerate((7,14)):
        cl=cls[rho]
        for o in range(25):
            w=o//5
            prods=[i for i in range(N) if F[nt[i],o]]
            for h in range(76):
                j=int(cl[h]); row=1<<imu(o,ri,j)
                for i in prods:
                    n=nt[i]
                    if X0[n,1,h]: row|=1<<ic(i,0,ri,j)
                    if X0[n,0,h]: row|=1<<ic(i,1,ri,j)
                for t in range(r):
                    if S[t][o]: row|=1<<ig(t,ri,h)
                rhs=int(D[o][h,rho]^D[o][h,0])
                cells.setdefault((w,ri,h),[]).append((row,rhs))
    return cells,nu
def greedy(cells, nu, order, forced_free=()):
    """add cells in 'order'; a cell whose 5 equations are inconsistent with the accepted ones is rejected (freed)."""
    piv={}
    def red(v,b):
        while v:
            p=v.bit_length()-1
            if p in piv:
                pv,pb=piv[p]; v^=pv; b^=pb
            else: return v,b
        return 0,b
    rej=[]
    for key in order:
        if key in forced_free: continue
        new=[]; ok=True; added=[]
        for row,rhs in cells[key]:
            v,b=red(row,rhs)
            if v:
                p=v.bit_length()-1; piv[p]=(v,b); added.append(p)
            elif b: ok=False; break
        if not ok:
            for p in added: del piv[p]
            rej.append(key)
    return rej,piv
