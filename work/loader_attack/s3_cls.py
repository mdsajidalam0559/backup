import sys
from lib import *
from s3_dump import rk
from collections import Counter
for k in map(int,sys.argv[1:]):
    d=np.load(f's3_parts_{k}.npz'); F=d['F']; Y=d['Y']; NR=[l for l in range(16) if l not in(7,14)]
    Yn=Y[:,NR][:,1:]; N=len(F)
    sup=[''.join('1' if F[i,7*j:7*j+7].any() else '0' for j in range(5)) for i in range(N)]
    first=[s.index('1') for s in sup]
    print(k,'by first word touched',Counter(first), 'supports',Counter(sup).most_common())
    for w in range(5):
        ids=[i for i in range(N) if first[i]==w]
        Fw=F[ids][:,7*w:7*w+7]; 
        V=np.array([np.kron(F[i][7*w:7*w+7],Yn[2*i+j]) for i in ids for j in (0,1)])
        Vall=np.array([np.kron(F[i][7*w:7*w+7],Yn[2*i+j]) for i in range(N) if first[i]<=w for j in (0,1)])
        print(f'  word {w}: products starting here {len(ids)}, out rank {rk(Fw)}, pair rank own {rk(V)}, with earlier {rk(Vall)}; cum fan rank of own block over words',[rk(F[ids][:,7*w:7*j+7]) for j in range(w,5)])
