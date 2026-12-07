import sys
from lib import *
k=int(sys.argv[1])
W=np.load('words_stage.npy')
c=load(k); ops=parse(c)
A,Z,Zo=states(k,W)
v=init_bits(c.num_qubits,A,Z)[:, :NV]   # forward only
pad=np.zeros(1232,bool)
def gf2rank(M):
    M=M.copy().astype(np.uint8); r=0
    for col in range(M.shape[1]):
        piv=np.nonzero(M[r:,col])[0]
        if len(piv)==0: continue
        p=r+piv[0]; M[[r,p]]=M[[p,r]]
        rows=np.nonzero(M[:,col])[0]; rows=rows[rows!=r]; M[rows]^=M[r]; r+=1
        if r==M.shape[0]: break
    return r
def desc(t):
    m=np.zeros(1232,bool); m[:NV]=t; M=m.reshape(77,16)[:76]   # last high row partial: drop
    lowonly = all((M==M[0]).all(axis=1)) 
    highonly = all((M.T==M[:,0]).all(axis=1))
    return ('L' if lowonly else 'H' if highonly else 'M')+str(gf2rank(M))
def tr(i,g,a,v):
    if g=='CCX':
        tgt='W%d.%d'%((a[2]-11)//7,(a[2]-11)%7) if 11<=a[2]<46 else 'q%d'%a[2]
        print(i,tgt,desc(v[a[0]]),desc(v[a[1]]),desc(v[a[0]]&v[a[1]]))
simulate(ops,v,tr)
