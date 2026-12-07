import numpy as np, kmb, sys
def load(p):
    f=open(p,'rb'); n=int(np.fromfile(f,np.int64,1)[0]); ex=np.fromfile(f,np.uint64,n).astype(np.int64); fi=np.fromfile(f,np.uint64,n).astype(np.int64); op=np.fromfile(f,np.int64,n); ns,ve,pe=np.fromfile(f,np.uint64,3)
    return ex,fi,op,int(ns)
ex,fi,op,ns=load(sys.argv[1] if len(sys.argv)>1 else 'data/base_salt0.out')
k=kmb.read('../tb_bundle/final/dqi.kmb')
base=k.ops[op]&0x7F
stages=[(0,'pre'),(28448576,'extract'),(32720112,'synthesis'),(38219412,'convert'),(42919782,'scan'),(66475599,'unconvert'),(71953101,'padded_unsyn'),(78433947,'unextract'),(84462844,'uninitial')]
sb=np.array([s[0] for s in stages]); si=np.searchsorted(sb,op,side='right')-1
for i,(s,nm) in enumerate(stages):
    m=si==i
    if not m.any(): continue
    print(f'{nm:14s} static {m.sum():7d} exec/shot {ex[m].sum()/ns:10.1f}  CCX {np.sum(m&(base==0x31))} CCZ {np.sum(m&(base==0x30))} CSWAP {np.sum(m&(base==0x32))}  fire0 {np.sum(m&(fi==0)&(ex>0))} (exec {ex[m&(fi==0)].sum()/ns:.1f})  fire==exec {np.sum(m&(fi==ex)&(ex>0))} (exec {ex[m&(fi==ex)&(ex>0)].sum()/ns:.1f})')
print('total exec', ex.sum()/ns)
