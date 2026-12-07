import sys
from lib import *
from tensor import rank
from collections import Counter
d=sys.argv[1]; k=int(sys.argv[2]); W=np.load(sys.argv[3])
c=load(k,d); ops=parse(c)
A,Z,Zo=states(k,W)
v=init_bits(c.num_qubits,A,Z)[:, :NV]
def mix(t):
    m=np.zeros(1232,np.uint8); m[:NV]=t; M=m.reshape(77,16)[:76].T
    return M[1:,1:]^M[:1,1:]^M[1:,:1]^M[0,0]
seq=[]
def tr(i,g,a,v):
    if g=='CCX':
        w=11<=a[2]<46
        seq.append(('W' if w else 'A')+str(rank(mix(v[a[0]]&v[a[1]]))))
simulate(ops,v,tr)
# run-length
out=[];prev=None;n=0
for s in seq:
    if s==prev: n+=1
    else:
        if prev: out.append(f'{prev}x{n}')
        prev=s;n=1
out.append(f'{prev}x{n}')
print(k,len(seq),Counter(seq),' '.join(out[:30]))
