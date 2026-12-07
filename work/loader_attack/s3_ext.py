"""Session 3 extraction (v10 loaders). For loader k saves s3_dec_k.npz:
 fan (nprod x 35) unique fan-out of every CCX product on the 35 output bits (XOR diff of words, physical bits),
 X,Y (nprod x NV) operand truth tables, isw, tgt qubit."""
import sys
from lib import *
from gf2 import Basis
D=f"{ROOT}/work/v10/stage/dfthcsos"
def bits(t): return int.from_bytes(np.packbits(np.asarray(t)[::-1].astype(np.uint8)).tobytes(),'big')
def extract(k, W=None, d=D):
    if W is None: W=np.load('table_words.npy')
    c=load(k,d); ops=parse(c); A,Z,Zo=states(k,W)
    v=init_bits(c.num_qubits,A,Z)[:, :NV]; P=[]
    def tr(i,g,a,v):
        if g=='CCX': P.append((a[2], v[a[0]].copy(), v[a[1]].copy(), i))
    simulate(ops,v,tr)
    Dk=W[k]^(W[k-1] if k else 0)
    base=[np.ones(NV,bool)]+[((np.arange(NV)>>i)&1).astype(bool) for i in range(11)]
    if k>0:
        for j in range(5): base.append(((W[k-1][:,j]>>5 ^ W[k-1][:,j]>>6)&1).astype(bool))
    funcs=base+[p[1]&p[2] for p in P]; nb=len(base)
    B=Basis()
    for idx,f in enumerate(funcs): assert B.add(bits(f),1<<idx)
    fan=np.zeros((len(P),35),np.uint8); lin=np.zeros((nb,35),np.uint8)
    for j in range(5):
        for b in range(7):
            r,combo=B.reduce(bits(((Dk[:,j]>>b)&1).astype(bool)))
            assert r==0
            for n in range(len(P)):
                if combo>>(nb+n)&1: fan[n,j*7+b]=1
            for n in range(nb):
                if combo>>n&1: lin[n,j*7+b]=1
    return dict(fan=fan,lin=lin,X=np.array([p[1] for p in P]),Y=np.array([p[2] for p in P]),
                tgt=np.array([p[0] for p in P]),pos=np.array([p[3] for p in P]),D=Dk)
if __name__=='__main__':
    for k in map(int,sys.argv[1:]):
        o=extract(k); np.savez_compressed(f's3_dec_{k}.npz',**o)
        isw=(o['tgt']>=11)&(o['tgt']<46)
        print(k,'products',len(isw),'word',isw.sum(),'cache used in outputs',(o['fan'][~isw].sum(1)>0).sum(), 'lin used', o['lin'].sum(1))
