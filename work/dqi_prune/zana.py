import numpy as np
KS=list(range(18,36)); A=[]
for k in KS:
    d=open(f'runs/zmap/k{k}.bin','rb').read(); n,s,st=np.frombuffer(d[:24],np.int64)
    dep=np.frombuffer(d[24:24+n],np.uint8); A.append(np.frombuffer(d[24+n:],np.uint8).reshape(n,900))
A=np.array(A).astype(bool)  # (18, ncp, 900) True = nonzero somewhere
ncp=A.shape[1]; T=s+st*np.arange(ncp)
free=(~A).all(0).sum(1)
def grp(j):  # wires zero for all k<=j, nonzero for every k>j  -> (ncp,) counts
    lo=[i for i,k in enumerate(KS) if k<=j]; hi=[i for i,k in enumerate(KS) if k>j]
    return ((~A[lo]).all(0) & A[hi].all(0)).sum(1)
G={j:grp(j) for j in range(18,35)}
np.savez('runs/zana.npz',T=T,dep=dep,free=free,**{f'g{j}':G[j] for j in G})
need={'v837@60140097':(60140097,range(18,23)),'v78@60915357':(60915357,range(18,21)),'v26@53662234':(53662234,range(27,31)),'v328@55005918':(55005918,range(23,27))}
for name,(t0,js) in need.items():
    ok=(T>t0)&(dep==0)
    for j in js: ok&=G[j]>=12
    idx=np.flatnonzero(ok)
    print(name,'checkpoints after HMR with all groups (>=12 wires each), depth 0:',len(idx))
    if len(idx):
        # list contiguous ranges
        rs=[]; a=idx[0]; b=a
        for i in idx[1:]:
            if i==b+1: b=i
            else: rs.append((a,b)); a=b=i
        rs.append((a,b))
        for a,b in rs[:12]: print('   ',T[a],'-',T[b],'free min',free[a:b+1].min(),'max',free[a:b+1].max(),'groups',[int(G[j][a]) for j in js])
