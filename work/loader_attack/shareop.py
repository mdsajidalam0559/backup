import sys
from lib import *
from collections import defaultdict
for k in range(15):
    W=np.load('words_stage.npy')
    c=load(k); ops=parse(c)
    A,Z,Zo=states(k,W)
    v=init_bits(c.num_qubits,A,Z)[:, :NV]
    P=[]
    def tr(i,g,a,v):
        if g=='CCX': P.append((a[2]>=11 and a[2]<46, v[a[0]].copy(), v[a[1]].copy()))
    simulate(ops,v,tr)
    d=defaultdict(list)
    for n,(w,x,y) in enumerate(P):
        for t in (x,y):
            key=(t if not t[0] else ~t).tobytes()   # normalize complement
            d[key].append(n)
    shared=[(len(l),l) for l in d.values() if len(l)>1]
    shared.sort(reverse=True)
    print(k,'operands shared by >1 products:',len(shared),'largest',[s[0] for s in shared[:8]])
