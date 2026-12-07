"""track.py -- which wire holds exactly a given quantity bit (sample lanes, all 3 modes) over time."""
import sys, math, numpy as np, span
d=np.load('snap_c.npz'); init,wid,val,xs=d['init'],d['wid'],d['val'],d['xs']
x=xs.astype(np.int64); lg=np.floor(np.log2(x)).astype(np.int64); k=(21-lg)//2; n=x<<(2*k)
s=np.array([math.isqrt(int(v)) for v in n])
def toint(b): return int.from_bytes(np.packbits(b.astype(np.uint8),bitorder='little').tobytes(),'little')
NS=len(xs)
tg={}
for j in range(11): b=((s>>j)&1); tg['s%d'%j]=toint(np.concatenate([b,b,b]))
for j in range(4): b=((k>>j)&1); tg['k%d'%j]=toint(np.concatenate([b,b,b]))
times=list(range(6000,57500,500))
for t,vecs in span.states_at(init,wid,val,times):
    row=[]
    for nm,v in tg.items():
        hit=[q for q in range(37) if vecs[q]==v]
        row.append('%s:%s'%(nm,hit[0] if hit else '-'))
    print(t,' '.join(row))
