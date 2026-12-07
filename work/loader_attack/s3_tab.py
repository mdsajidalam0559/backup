"""mixed tensor of loader k from the table: outputs x low x high, ranks on normal rows vs all rows."""
import sys
from lib import *
from s3_dump import rk
NRW=[l for l in range(16) if l not in(7,14)]
def tensor(k,W,rows=None):
    D=W[k]^(W[k-1] if k else 0); out=[]
    for j in range(5):
        for b in range(1,6):
            t=np.zeros(1232,np.uint8); t[:NV]=(D[:,j]>>b)&1; G=t.reshape(77,16)[:76]   # h x l (76 full blocks)
            M=G^G[:1,:]^G[:,:1]^G[0,0]
            out.append(M.T)  # l x h
    return np.array(out)   # 25 x 16 x 76
if __name__=='__main__':
    W=np.load('table_words.npy')
    for k in map(int,sys.argv[1:]):
        T=tensor(k,W)
        Tn=T[:,NRW,:]
        print(k,'out rank all rows',rk(T.reshape(25,-1)),'normal rows',rk(Tn.reshape(25,-1)),
              'low-mode rank',rk(T.transpose(1,0,2).reshape(16,-1)),'high-mode rank',rk(T.transpose(2,0,1).reshape(76,-1)),
              'unfold (out*low)x high normal',rk(Tn.reshape(-1,76)))
