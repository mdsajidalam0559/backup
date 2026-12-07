"""semantic.py -- which wires are affine combos of known quantities (zero-mode sample lanes)."""
import sys, math, numpy as np, span
d=np.load('snap_c.npz'); init,wid,val,xs=d['init'],d['wid'],d['val'],d['xs']
NS=len(xs)
x=xs.astype(np.int64); lg=np.floor(np.log2(x)).astype(np.int64); k=(21-lg)//2; n=x<<(2*k)
s=np.array([math.isqrt(int(v)) for v in n]); r=n-s*s
cands={}
def add(nm,v,nb):
    for j in range(nb): cands['%s%d'%(nm,j)]=((v>>j)&1).astype(np.int64)
Q=np.array([math.isqrt(int(v)<<4) for v in n]); dd=2*Q+1; hh=((n<<6)-dd*dd)//64; add("Q",Q,13); add("h",hh&((1<<12)-1),12); add("n",n,22); add("s",s,12); add("r",r,13); add("k",k,4); add("x",x,22)
for e in (32,34,36,38,40,42):
    y=np.array([ (1<<e)//math.isqrt(int(v)<<20) if False else int(math.floor(2**e/math.sqrt(int(v)))) for v in n]); add('y%d_'%e,y,e-9)
for j in range(11): cands['k=%d'%j]=(k==j).astype(np.int64)
names=list(cands)
def toint(b): return int.from_bytes(np.packbits(b.astype(np.uint8),bitorder='little').tobytes(),'little')
cv=[toint(cands[c]) for c in names]
ones=(1<<NS)-1
def zpart(v): return (v>>NS)&ones   # zero-mode lanes
times=[int(t) for t in sys.argv[1:]]
for t,vecs in span.states_at(init,wid,val,times):
    B=span.Basis(); B.add(ones,0)
    for i,c in enumerate(cv): B.add(c,1<<i)
    print('== t',t)
    for q in range(37):
        v=zpart(vecs[q])
        if not v: continue
        rr,c=B.reduce(v)
        if rr: print('  q%-2d ?'%q); continue
        terms=[names[i] for i in range(len(names)) if (c>>i)&1]
        print('  q%-2d = %s'%(q,' + '.join(terms[:8])+(' ...(%d)'%len(terms) if len(terms)>8 else '')))
