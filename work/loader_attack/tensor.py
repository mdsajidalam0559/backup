import numpy as np, sys
sys.path.insert(0,'.')
W=np.load('words_stage.npy'); DEAD=np.load('dead_stage.npy')
def rank(M):
    M=(M.copy()&1).astype(np.uint8); r=0; rows,cols=M.shape
    for c in range(cols):
        p=np.nonzero(M[r:,c])[0]
        if len(p)==0: continue
        p=r+p[0]; M[[r,p]]=M[[p,r]]; idx=np.nonzero(M[:,c])[0]; idx=idx[idx!=r]; M[idx]^=M[r]; r+=1
        if r==rows: break
    return r
def mixed(k):
    D=W[k]^(W[k-1] if k else 0)
    outs=[]
    for j in range(5):
        for b in range(7):
            t=np.zeros(1232,np.uint8); t[:1219]=(D[:,j]>>b)&1
            M=t.reshape(77,16)[:76].T   # 16 x 76  (l, h)
            Mx=M[1:,1:]^M[:1,1:]^M[1:,:1]^M[0,0]
            outs.append(Mx)
    return np.array(outs)  # 35 x 15 x 75
if __name__=="__main__":
 for k in range(15):
    T=mixed(k)
    # output-mode rank (how many independent outputs mod pure parts)
    r1=rank(T.reshape(35,-1)); 
    U3=T.transpose(0,1,2).reshape(35*15,75); r3=rank(U3)
    U2=T.transpose(1,0,2).reshape(15,-1); r2=rank(U2)
    sl=[rank(T[o]) for o in range(35)]
    print(k,'out-rank',r1,'low-rank',r2,'high-rank',r3,'slice ranks',sl)
