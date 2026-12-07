"""track every qubit as a GF(2) linear combination of atoms: a0..a10, z0..z34 (input words), const, product atoms P_n."""
import sys
from lib import *
def symtrack(ops, nq, cb=None):
    NA=11; NZ=35
    val=[0]*nq   # bitsets; atom index: 0..10 addr, 11..45 z, 46 const, 47+n product n
    for i in range(NA+NZ): val[i]=1<<i
    pinfo=[]
    for i,(g,a,cond,l) in enumerate(ops):
        if g=='CX': val[a[1]]^=val[a[0]]
        elif g=='X': val[a[0]]^=1<<46
        elif g=='CCX':
            n=len(pinfo); pinfo.append((i,val[a[0]],val[a[1]],a[2],val[a[2]]))
            if cb: cb(n,i,a,val)
            val[a[2]]^=1<<(47+n)
        elif g in('HMR','MR','R'): val[a[0]]=0
        elif g=='SWAP': val[a[0]],val[a[1]]=val[a[1]],val[a[0]]
    return val,pinfo
def cats(m, kind):
    """kind[n] = category of product atom n"""
    s={}
    for b in range(m.bit_length()):
        if m>>b&1:
            if b<4: c='lo'
            elif b<11: c='hi'
            elif b<46: c='z%d'%((b-11)%7)
            elif b==46: c='1'
            else: c=kind[b-47]
            s[c]=s.get(c,0)+1
    return s
if __name__=='__main__':
    k=int(sys.argv[1])
    c=load(k); ops=parse(c)
    # first get product categories from struct classification
    W=np.load('words_stage.npy')
    lines=open(f's{k}.txt').read().split('\n') if len(sys.argv)<3 else None
    kind=[]
    for L in lines:
        if not L: continue
        t=L.split(); tg=t[1]; pc=t[4]
        kind.append(('W' if tg.startswith('W') else 'A')+pc[0])
    def cb(n,i,a,val):
        if kind[n].startswith('W') or kind[n]=='AM':
            print(n,i,kind[n],'x',cats(val[a[0]],kind),'y',cats(val[a[1]],kind))
    symtrack(ops,c.num_qubits,cb)
