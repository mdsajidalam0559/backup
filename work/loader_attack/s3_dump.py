"""Session 3: per-CCX dump on v10 loaders: target, GF(2) rank of the (h x l) matrix of each operand and of product."""
import sys
from lib import *
D=f"{ROOT}/work/v10/stage/dfthcsos"
def mat(t):
    m=np.zeros(1232,np.uint8); m[:NV]=t; return m.reshape(77,16)[:76]
def rk(M):
    M=M.copy()%2; r=0
    for c in range(M.shape[1]):
        p=np.nonzero(M[r:,c])[0]
        if len(p)==0: continue
        p=r+p[0]; M[[r,p]]=M[[p,r]]; i=np.nonzero(M[:,c])[0]; i=i[i!=r]; M[i]^=M[r]; r+=1
        if r==M.shape[0]: break
    return r
def kind(M):
    if not M.any(): return '0'
    lo=(M==M[:1]).all(); hi=(M==M[:,:1]).all()
    return 'C' if lo and hi else 'L' if lo else 'H' if hi else 'M%d'%rk(M)
if __name__=='__main__':
    k=int(sys.argv[1]); W=np.load('table_words.npy')
    c=load(k,D); ops=parse(c); A,Z,Zo=states(k,W)
    v=init_bits(c.num_qubits,A,Z)[:, :NV]
    n=[0]
    def tr(i,g,a,v):
        if g=='CCX':
            t='W%d.%d'%((a[2]-11)//7,(a[2]-11)%7) if 11<=a[2]<46 else 'q%d'%a[2]
            def nm(q): return ('w%d.%d'%((q-11)//7,(q-11)%7) if 11<=q<46 else 'a%d'%q if q<11 else 'q%d'%q)
            print(n[0],i,t,nm(a[0]),kind(mat(v[a[0]])),nm(a[1]),kind(mat(v[a[1]])),'->',kind(mat(v[a[0]]&v[a[1]])),'tgtold',kind(mat(v[a[2]])))
            n[0]+=1
        if g in('HMR',) : print('   HMR',a, i)
    simulate(ops,v,tr)
