import sys
from lib import *
W=np.load('words_stage.npy')
for k in range(15):
    c=load(k); ops=parse(c)
    A,Z,Zo=states(k,W)
    v=init_bits(c.num_qubits,A,Z)[:, :NV]
    P=[]
    def tr(i,g,a,v):
        if g=='CCX': P.append((11<=a[2]<46, int((v[a[0]]&v[a[1]]).sum())))
    simulate(ops,v,tr)
    ws=sorted(w for t,w in P if t)
    print(k,'word-products',len(ws),'min weights',ws[:10],'tail weights',[w for t,w in P[-6:]])
