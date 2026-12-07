import sys
from lib import *
from s3_dump import rk
for k in map(int,sys.argv[1:]):
    o=np.load(f's3_dec_{k}.npz'); isw=(o['tgt']>=11)&(o['tgt']<46); F=o['fan'][isw]; n=len(F)
    print(k,'rank fan word',rk(F),'all',rk(o['fan']),'cache fan rank',rk(o['fan'][~isw]))
    print(' prefix rank ',[rk(F[:m]) for m in range(1,n+1)])
    print(' suffix rank ',[rk(F[m:]) for m in range(n)])
    # word support pattern
    sup=[''.join('1' if F[i,7*j:7*j+7].any() else '0' for j in range(5)) for i in range(n)]
    from itertools import groupby
    print(' supports', [(s,len(list(g))) for s,g in groupby(sup)])
    print(' tgts', [(int(t),len(list(g))) for t,g in groupby(((o['tgt'][isw]-11)//7))])
