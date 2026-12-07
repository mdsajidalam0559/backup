import sys
from lib import *
from gf2 import Basis
k=int(sys.argv[1])
W=np.load('words_stage.npy'); DEAD=np.load('dead_stage.npy')
c=load(k); ops=parse(c)
A,Z,Zo=states(k,W)
v=init_bits(c.num_qubits,A,Z)[:, :NV]
prods=[]  # (op index, target, truth table)
def tr(i,g,a,v):
    if g=='CCX': prods.append((i,a[2],v[a[0]]&v[a[1]]))
simulate(ops,v,tr)
D=W[k]^(W[k-1] if k else 0)
# base functions: const, address bits, carriers (bit5^bit6 of input words, invariant for k>=1)
base=[np.ones(NV,bool)]+[((np.arange(NV)>>i)&1).astype(bool) for i in range(11)]
if k>0:
    for j in range(5): base.append(((W[k-1][:,j]>>5 ^ W[k-1][:,j]>>6)&1).astype(bool))
free_dead = DEAD[k].copy()
if k<14: free_dead[:]=False   # dead cells of batch k only free for k=14 (no neighbour)
print('batch',k,'products',len(prods),'free dead words',free_dead.sum())
def tobits(t, rowmask):
    t=t[rowmask]; return int(''.join('1' if x else '0' for x in t[::-1]) or '0',2)
leafs=[n for n,(i,tg,t) in enumerate(prods) if 11<=tg<46]
res={}
for j in range(5):
    live=~free_dead[:,j]
    for b in range(6):
        tgt=((D[:,j]>>b)&1).astype(bool)
        B=Basis()
        funcs=[('base',x) for x in base]+[('p%d'%n,p[2]) for n,p in enumerate(prods)]
        vecs=[tobits(f,live) for _,f in funcs]
        for idx,vv in enumerate(vecs): B.add(vv,1<<idx)
        r,combo=B.reduce(tobits(tgt,live))
        assert r==0, (j,b)
        res[(j,b)]=(B,vecs,tobits(tgt,live))
print('all outputs in span. rank per output basis:', len(B.piv))
# removal test: for each product n, can all outputs be expressed without it?
# rebuild bases excluding n is expensive; instead for each output compute the set of products that are ESSENTIAL
# (in every representation): n is essential iff span(others) does not contain target.
nf=len(base)
ess=np.zeros(len(prods),int)
for (j,b),(B0,vecs,t) in res.items():
    # basis of all vectors except n: compute via one elimination with n last? do direct: rank test
    for n in range(len(prods)):
        B=Basis()
        for idx,vv in enumerate(vecs):
            if idx!=nf+n: B.add(vv,0)
        r,_=B.reduce(t)
        if r: ess[n]+=1
    print(j,b,'essential so far', (ess>0).sum(), flush=True)
print('products not essential for any output:', [n for n in range(len(prods)) if ess[n]==0])
