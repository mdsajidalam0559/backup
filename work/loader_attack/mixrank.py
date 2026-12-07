import sys
from lib import *
from tensor import rank
from collections import Counter
k=int(sys.argv[1])
W=np.load('words_stage.npy')
c=load(k); ops=parse(c)
A,Z,Zo=states(k,W)
v=init_bits(c.num_qubits,A,Z)[:, :NV]
P=[]
def mix(t):
    m=np.zeros(1232,np.uint8); m[:NV]=t; M=m.reshape(77,16)[:76].T
    return M[1:,1:]^M[:1,1:]^M[1:,:1]^M[0,0]
def tr(i,g,a,v):
    if g=='CCX': P.append((11<=a[2]<46, rank(mix(v[a[0]]&v[a[1]])), rank(mix(v[a[0]])), rank(mix(v[a[1]]))))
simulate(ops,v,tr)
print('k',k,'all',Counter((w,r) for w,r,_,_ in P))
print(' operand mixed ranks of word-products', Counter((a,b) for w,r,a,b in P if w))
