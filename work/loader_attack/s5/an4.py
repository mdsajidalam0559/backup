# decompose leaf operands into cache basis; check which transient items live
from s5_common import *
from gf2 import Basis, pack
k=int(sys.argv[1]); d=np.load(f'{H}/dec_{k}.npz'); x=np.load(f'{H}/x_{k}.npz')
tg=d['tgt']; isw=(tg>=11)&(tg<46); pos=d['pos']
X=d['X'];Y=d['Y']
NP=len(tg)
base=[np.ones(NV,bool)]+[((np.arange(NV)>>i)&1).astype(bool) for i in range(11)]
if k>0:
    a=np.arange(NV); base+= [(a&1)&(a>>1)&1, (a&1)&(a>>2)&1, (a>>1)&(a>>2)&1]
    base=[np.asarray(b,bool) for b in base]
nb=len(base)
cache=[n for n in range(NP) if not isw[n]]
funcs=base+[X[n]&Y[n] for n in cache]
def bits(t): return int.from_bytes(np.packbits(np.asarray(t)[::-1].astype(np.uint8)).tobytes(),'big')
B=Basis()
for i,f in enumerate(funcs): assert B.add(bits(f),1<<i), i
# lifetime of cache qubits: tgt qubit reused -> previous item dead after next compute of same qubit
tq={}; life={}
for j,n in enumerate(cache):
    life[j]=[pos[n],None]
    q=tg[n]
    if q in tq: life[tq[q]][1]=pos[n]
    tq[q]=j
print('cache items',len(cache),'qubits',len(set(tg[cache])))
rows=[]
for n in np.nonzero(isw)[0]:
    used=set()
    for f in (X[n],Y[n]):
        r,c=B.reduce(bits(f)); assert r==0
        used|={i-nb for i in range(nb,nb+len(cache)) if c>>i&1}
    dead=[j for j in used if not (life[j][0]<pos[n] and (life[j][1] is None or life[j][1]>pos[n]))]
    trans=[j for j in used if life[j][1] is not None or tg[cache[j]]>=123]
    rows.append((n,len(used),len(trans),len(dead)))
print('leaf n, #cache items used, #transient used, #used-but-not-live')
for r in rows: print(*r)
