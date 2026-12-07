"""Exact local-slack tests on a loader family (no word change):
 - rank of {base functions, all products} on live rows (dependency => exact redundancy candidate)
 - products with zero fan-out in the unique output representation and not used as a CCX operand (dead writes)
 - for k = 14 (and k = 13 with chain-dead cells): single-product deletion with exact-dead rows free."""
import sys
from lib import *
from gf2 import Basis
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
d=sys.argv[1]; ks=[int(x) for x in sys.argv[2:]] or list(range(15))
fam=[load(k,d) for k in range(15)]
w,lay,t=recover_words_from_circuits(fam,num_vectors=NV,num_angles=75,shots_per_address=1,seed=1)
W=w.reshape(NV,15,5).transpose(1,0,2)
T=np.load('table_words.npy'); DEAD=np.load('dead_stage.npy')
print('family words == table words:', np.array_equal(W,T), 'live diffs', int(((W!=T)&~DEAD).sum()))
def bits(t): return int(np.packbits(t[::-1].astype(np.uint8)).tobytes().hex() or '0',16)
for k in ks:
    c=fam[k]; ops=parse(c); A,Z,Zo=states(k,W)
    v=init_bits(c.num_qubits,A,Z)[:, :NV]; prods=[]; opsrc=[]
    def tr(i,g,a,v):
        if g=='CCX': prods.append((v[a[0]]&v[a[1]]).copy())
    # track which product atoms appear in later operands via symbolic linear tracking
    from symlin import symtrack
    used=set()
    def cb(n,i,a,val):
        for q in a[:2]:
            m=val[q]>>47
            j=0
            while m:
                if m&1: used.add(j)
                m>>=1; j+=1
    symtrack(ops,c.num_qubits,cb)
    simulate(ops,v,tr)
    D=W[k]^(W[k-1] if k else 0)
    base=[np.ones(NV,bool)]+[((np.arange(NV)>>i)&1).astype(bool) for i in range(11)]
    if k>0:
        for j in range(5): base.append(((W[k-1][:,j]>>5 ^ W[k-1][:,j]>>6)&1).astype(bool))
    funcs=base+prods; nb=len(base)
    B=Basis(); rk=0
    for idx,f in enumerate(funcs):
        if B.add(bits(f),1<<idx): rk+=1
    fan=np.zeros(len(prods),int)
    for j in range(5):
        for b in range(7):
            r,combo=B.reduce(bits(((D[:,j]>>b)&1).astype(bool)))
            assert r==0,(k,j,b)
            for n in range(len(prods)):
                if combo>>(nb+n)&1: fan[n]+=1
    deadw=[n for n in range(len(prods)) if fan[n]==0 and n not in used]
    msg=f'k{k}: {len(prods)} CCX, rank {rk}/{len(funcs)} (dependent: {len(funcs)-rk}), dead writes {deadw}'
    free=None
    if k==14: free=DEAD[14]
    if k==13: free=DEAD[13]&DEAD[14]
    if free is not None and free.any():
        leaves=[n for n in range(len(prods)) if n not in used]
        dele=[]
        for m in leaves:
            ok=True
            for j in range(5):
                mask=~free[:,j]
                Bm=Basis()
                for idx,f in enumerate(funcs):
                    if idx!=nb+m: Bm.add(bits(f[mask]),0)
                for b in range(7):
                    if Bm.reduce(bits(((D[:,j]>>b)&1).astype(bool)[mask]))[0]:
                        ok=False; break
                if not ok: break
            if ok: dele.append(m)
        msg+=f'; deletable with dead rows free ({int(free.sum())} words): {dele}'
    print(msg, flush=True)
