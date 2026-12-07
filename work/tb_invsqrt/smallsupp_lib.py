import numpy as np
def nullspace_small(M):
    # M: (nfeat, nlanes) uint8 ; find combos c with c·M[:,big]=0 ; return basis of combos
    A=M[:,63:].copy(); n=A.shape[0]
    comb=np.eye(n,dtype=np.uint8)
    r=0
    for col in range(A.shape[1]):
        nz=np.flatnonzero(A[r:,col])
        if len(nz)==0: continue
        k=r+nz[0]
        A[[r,k]]=A[[k,r]]; comb[[r,k]]=comb[[k,r]]
        m=A[:,col].astype(bool); m[r]=False
        A[m]^=A[r]; comb[m]^=comb[r]
        r+=1
        if r==n: break
    return comb[r:]
