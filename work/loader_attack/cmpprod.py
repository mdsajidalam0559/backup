import sys
from lib import *
OZ='/home/sajid/Work/google_quantum_ai/external/ozertuu_33138/out/unz/dfthcsos'
def prods(d,k,W):
    c=load(k,d); ops=parse(c); A,Z,Zo=states(k,W)
    v=init_bits(c.num_qubits,A,Z)[:, :NV]; P=[]
    def tr(i,g,a,v):
        if g=='CCX': P.append((11<=a[2]<46, (v[a[0]]&v[a[1]]).copy(), v[a[0]].copy(), v[a[1]].copy(), i))
    simulate(ops,v,tr); return P
Ws=np.load('words_stage.npy'); Wo=np.load('words_oz.npy')
for k in map(int,sys.argv[1:]):
    Pm=prods(STAGE,k,Ws); Po=prods(OZ,k,Wo)
    hm={p[1].tobytes():n for n,p in enumerate(Pm)}
    same=[n for n,p in enumerate(Po) if p[1].tobytes() in hm]
    print(k,'maoxin',len(Pm),'oz',len(Po),'oz products identical (as functions) to a maoxin product:',len(same))
    print('   oz positions not matched:',[n for n in range(len(Po)) if n not in same])
    print('   maoxin positions not matched:',sorted(set(range(len(Pm)))-{hm[Po[n][1].tobytes()] for n in same}))
