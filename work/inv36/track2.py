import sys, math, numpy as np, span
d=np.load('snap_c.npz'); init,wid,val,xs=d['init'],d['wid'],d['val'],d['xs']
x=xs.astype(np.int64); lg=np.floor(np.log2(x)).astype(np.int64); k=(21-lg)//2; n=x<<(2*k)
y=np.array([int(math.floor(2**32/math.sqrt(int(v)))) for v in n])
def toint(b): return int.from_bytes(np.packbits(b.astype(np.uint8),bitorder='little').tobytes(),'little')
tg={}
y21=(y>>21)&1
for j in range(0,22):
    b=((y>>j)&1)^y21; tg['d%d'%j]=toint(np.concatenate([b,b,b]))
    b=((y>>j)&1); tg['y%d'%j]=toint(np.concatenate([b,b,b]))
a,b,st=map(int,sys.argv[1:4])
for t,vecs in span.states_at(init,wid,val,list(range(a,b,st))):
    row=[]
    for nm,v in tg.items():
        hit=[q for q in range(37) if vecs[q]==v or vecs[q]==v^((1<<(3*len(xs)))-1)]
        if hit: row.append('%s:%s'%(nm,hit[0]))
    print(t,' '.join(row))
