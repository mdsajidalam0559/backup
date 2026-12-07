import sys
from lib import *
k=int(sys.argv[1])
c=load(k); ops=parse(c)
v=full_init(c.num_qubits)
def supp(tt):
    m=np.nonzero(anf(tt))[0]; s=0
    for x in m: s|=int(x)
    return ''.join(str(i) if s>>i&1 else '.' for i in range(11)), len(m), max([bin(int(x)).count('1') for x in m],default=0)
def tr(i,g,a,v):
    if g=='CCX':
        tgt='W%d.%d'%((a[2]-11)//7,(a[2]-11)%7) if 11<=a[2]<46 else 'q%d'%a[2]
        print(i, tgt, 'x:',supp(v[a[0]]),'y:',supp(v[a[1]]), 'prod:', supp(v[a[0]]&v[a[1]]))
simulate(ops,v,tr)
