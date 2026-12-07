import os, sys
os.environ['KS']='0,1,2,3,4,5,6,7'
import sem, ls2, numpy as np
ops=ls2.load(); xs=sem.sample(8000); D,V=sem.named(xs); k=np.array(V['k']); n=np.array(V['n'])
s=ls2.LS(xs); i=0
for T in sorted(int(a) for a in sys.argv[1:]):
    while i<T: s.step(ops[i],i); i+=1
    out=[]
    for w in range(37):
        v=s.lane(s.W[w])
        if v.any() and not v[k==0].any():
            # describe: per k density
            out.append('w%d['%w+' '.join('%d:%.2f'%(kk,v[k==kk].mean()) for kk in range(1,8))+']')
    print(T,len(out),' '.join(out))
