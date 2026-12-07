import numpy as np, sys, glob, os
NQ=900; W=64; NS=W*64
def load(k):
    a=np.fromfile(f'dump_{k}.bin',np.uint64); Q=a[:NQ*W].reshape(NQ,W)
    bits=np.unpackbits(Q.view(np.uint8).reshape(NQ,W*8),axis=1,bitorder='little').astype(np.uint8)
    return bits  # NQ x 4096
def solve(A,b):
    """A: n x S (rows = candidate functions), b: S. find x with x@A = b over GF2; returns support or None"""
    M=np.concatenate([A,b[None]],0).T.copy()  # S x (n+1)
    n=A.shape[0]; piv=[]; r=0
    for c in range(n+1):
        rows=np.nonzero(M[r:,c])[0]
        if len(rows)==0: continue
        p=r+rows[0]; M[[r,p]]=M[[p,r]]
        nz=np.nonzero(M[:,c])[0]; nz=nz[nz!=r]; M[nz]^=M[r]
        piv.append(c); r+=1
        if r==M.shape[0]: break
    if n in piv: return None
    x=np.zeros(n,np.uint8)
    for i,c in enumerate(piv): x[c]=M[i,n]
    return np.nonzero(x)[0]
H=122403952
v=load(H)[837]
print('v weight',v.sum(),'of',NS)
for f in sorted(glob.glob('dump_*.bin'),key=lambda s:int(s[5:-4])):
    k=int(f[5:-4]); B=load(k)
    live=[q for q in range(NQ) if B[q].any() and not (k==H and q==837)]
    A=np.concatenate([np.ones((1,NS),np.uint8),B[live]],0)
    s=solve(A,v)
    print(k,'live',len(live),'rank?', 'IN SPAN: '+str([('1' if i==0 else live[i-1]) for i in s]) if s is not None else 'not in span')
