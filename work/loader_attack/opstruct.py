import sys
from lib import *
from collections import Counter
d=sys.argv[1]; k=int(sys.argv[2]); W=np.load(sys.argv[3])
c=load(k,d); ops=parse(c); A,Z,Zo=states(k,W)
v=init_bits(c.num_qubits,A,Z)[:, :NV]
def mixed(t):
    m=np.zeros(1232,np.uint8); m[:NV]=t; M=m.reshape(77,16)[:76]   # h x l
    return (M[1:,1:]^M[:1,1:]^M[1:,:1]^M[0,0])  # 75 x 15
def colspace(M):
    # row-reduce M^T to get basis of low-vector span (columns live in low space=15)
    X=M.T.copy()%2  # 15 x 75 -> rows low coords? we want span of low vectors = row space of M (rows h) in F^15
    R=M.copy().astype(np.uint8); basis=[]
    r=0
    for col in range(R.shape[1]):
        p=np.nonzero(R[r:,col])[0]
        if len(p)==0: continue
        p=r+p[0]; R[[r,p]]=R[[p,r]]; idx=np.nonzero(R[:,col])[0]; idx=idx[idx!=r]; R[idx]^=R[r]; r+=1
        if r==R.shape[0]: break
    return tuple(tuple(x) for x in R[:r])
lows=Counter(); n=0
def tr(i,g,a,v):
    global n
    if g=='CCX' and 11<=a[2]<46:
        for q in a[:2]:
            lows[colspace(mixed(v[q]))]+=1
        n+=1
simulate(ops,v,tr)
print('word products',n,'distinct operand low-spans',len(lows))
for s,cnt in lows.most_common(8):
    print(cnt, [''.join(map(str,x)) for x in s])
