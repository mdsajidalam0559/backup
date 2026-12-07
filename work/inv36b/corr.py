import sys, math, sem, ls2, numpy as np
ops=ls2.load(); xs=sem.sample(); D0,V=sem.named(xs); N=len(xs)
ns=V['n']
y=[math.isqrt((1<<92)//n) for n in ns]
T=int(sys.argv[1]); s=sem.state_at(ops,xs,T)
for w in range(37):
    if not s.W[w]: continue
    best=[]
    for j in range(37):
        v=sem.pack([(a>>j)&1 for a in y]); d=bin(v^s.W[w]).count('1')/N
        best.append((min(d,1-d),j,d))
    best.sort(); print('w%d'%w, ' '.join('y%d:%.3f'%(j,d) for m,j,d in best[:3]))
