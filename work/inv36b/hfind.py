"""hfind.py M STEP: lanes = all n in [2^20,2^22) that are multiples of M (as k=0 inputs x=n, x<=max).
At each time, affine rank of the busy wires on these lanes vs number of busy wires. Deficiency = an affine
function of the data that is constant on every such n."""
import sys, numpy as np, ls2, sem
M=int(sys.argv[1]); step=int(sys.argv[2])
xs=np.arange(1<<20,3133452+1,M,dtype=np.int64); xs=xs[xs%M==0]
ops=ls2.load(); s=ls2.LS(xs); ones=s.ones
print('lanes',len(xs))
for i,op in enumerate(ops):
    if i%step==0 and 2000<=i<=53000:
        sp=sem.Span(); sp.add(ones,'1'); busy=0; dep=[]
        for w in range(37):
            if s.W[w]:
                busy+=1
                ok,c=sp.add(s.W[w],'w%d'%w)
                if not ok: dep.append('w%d=%s'%(w,'^'.join(sorted(c))))
        print(i,'busy',busy,'deficiency',len(dep),' ; '.join(dep)[:200])
    s.step(op,i)
