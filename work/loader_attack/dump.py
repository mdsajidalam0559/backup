import sys
from lib import *
k=int(sys.argv[1])
c=load(k); ops=parse(c)
v=full_init(c.num_qubits)
def tr(i,g,a,v):
    if g=='CCX':
        tgt='W%d.%d'%((a[2]-11)//7,(a[2]-11)%7) if 11<=a[2]<46 else 'q%d'%a[2]
        x=anf_str(v[a[0]]); y=anf_str(v[a[1]])
        print(f"{i:6d} CCX [{x}] * [{y}] -> {tgt}  (deg {anf(v[a[0]]&v[a[1]]).nonzero()[0].__len__()} terms)")
    elif g=='HMR':
        print(f"{i:6d} HMR q{a[0]} holds [{anf_str(v[a[0]])[:120]}]")
simulate(ops,v,tr)
