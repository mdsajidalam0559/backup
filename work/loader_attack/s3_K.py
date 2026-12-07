import sys
from lib import *
from s3_dump import rk,mat
for k in map(int,sys.argv[1:]):
    o=np.load(f's3_dec_{k}.npz'); isw=(o['tgt']>=11)&(o['tgt']<46)
    idx=np.nonzero(~isw)[0]; K={7:[],14:[]}
    for n in idx:
        G=mat(o['X'][n]&o['Y'][n]); y=G[0,:]^G[0,0]; R=G^y[None,:]^G[:,:1]
        for r in (7,14):
            if R[:,r].any(): K[r].append(G[:,r].copy())   # high function on that row
    for r in (7,14):
        Kr=np.array(K[r]); one=np.ones((1,76),np.uint8); Kt=np.vstack([one,Kr])
        prods=np.array([Kt[i]&Kt[j] for i in range(len(Kt)) for j in range(i+1)])
        print(k,'row',r,'items',len(Kr),'dim K~',rk(Kt),'dim K~K~',rk(prods),'weights',Kr.sum(1).tolist(),'pairwise overlaps',[int((Kr[i]&Kr[j]).sum()) for i in range(len(Kr)) for j in range(i)])
