"""Extract maoxin's wired decomposition: per word-product, fan-out over the 30 output bits (from the unique linear
representation of outputs), low parts of both operands, mixed rows. Saves dec_k.npz."""
import sys
from lib import *
from gf2 import Basis
k=int(sys.argv[1]); d=sys.argv[2] if len(sys.argv)>2 else STAGE; Wf=sys.argv[3] if len(sys.argv)>3 else 'words_stage.npy'
W=np.load(Wf)
c=load(k,d); ops=parse(c); A,Z,Zo=states(k,W)
v=init_bits(c.num_qubits,A,Z)[:, :NV]; P=[]
def tr(i,g,a,v):
    if g=='CCX': P.append((11<=a[2]<46, v[a[0]].copy(), v[a[1]].copy()))
simulate(ops,v,tr)
def grid(t):
    m=np.zeros(1232,np.uint8); m[:NV]=t; return m.reshape(77,16)   # h x l
def split(t):
    G=grid(t)[:76]
    rows=[l for l in range(16) if l not in (7,14)]
    y=G[0,:]^G[0,0]            # low part relative to (h=0,l=0)
    Ahi=G[:,0]                 # high part (l=0)
    R=G^y[None,:]^Ahi[:,None]  # residual: should be zero except columns 7,14
    return Ahi,y,R
D=W[k]^(W[k-1] if k else 0)
base=[np.ones(NV,bool)]+[((np.arange(NV)>>i)&1).astype(bool) for i in range(11)]
for j in range(5): base.append(((W[k-1][:,j]>>5 ^ W[k-1][:,j]>>6)&1).astype(bool))
funcs=base+[p[1]&p[2] for p in P]
B=Basis()
def bits(t): return int(''.join('1' if x else '0' for x in t[::-1]),2)
for idx,f in enumerate(funcs): B.add(bits(f),1<<idx)
fan=np.zeros((len(P),30),np.uint8)
for j in range(5):
    for b in range(6):
        r,combo=B.reduce(bits(((D[:,j]>>b)&1).astype(bool)))
        assert r==0
        for n in range(len(P)):
            if combo>>(len(base)+n)&1: fan[n,j*6+b]=1
out=dict(fan=fan, isw=np.array([p[0] for p in P]))
ys=[];bad=0
for n,(w,x,y) in enumerate(P):
    if not w: continue
    a1,ly,R1=split(x); a2,lz,R2=split(y)
    other=[l for l in range(16) if l not in (7,14)]
    if R1[:,other].any() or R2[:,other].any(): bad+=1
    ys.append((ly.tobytes(),lz.tobytes()))
print('word products',sum(p[0] for p in P),'operands with mixed part outside rows 7/14:',bad)
from collections import Counter
cy=Counter(y for pr in ys for y in pr); print('distinct low vectors',len(cy),'top',[c for _,c in cy.most_common(10)])
fw=fan[out['isw']].sum(1); print('fan-out weights (word products): mean',fw.mean(),'hist',np.bincount(fw))
fc=fan[~out['isw']].sum(1); print('cache products used directly in outputs:',(fc>0).sum(),'weights',fc[fc>0])
cf=Counter(fan[n].tobytes() for n in range(len(P)) if P[n][0]); print('distinct fan-outs among word products',len(cf),'max multiplicity',max(cf.values()))
np.savez(f'dec_{k}.npz',**out)
