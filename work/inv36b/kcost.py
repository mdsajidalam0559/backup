import os, sys
os.environ['KS']=sys.argv[1]
import sem, ls2, numpy as np
ops=ls2.load(); xs=sem.sample(6000)
sims=[ls2.LS(xs,mode=m,seed=sd) for m,sd in (('zero',0),('one',0),('rand',1))]
wd=np.zeros(len(ops),int)
for i,op in enumerate(ops):
    for s in sims: s.step(op,i)
    wd[i]=sum(1 for w in range(37) if any(s.W[w] for s in sims))
st=[('NORM',0,750),('ROOT',750,2750),('ROOT-EXT',2750,4300),('PRE-DIV',4300,7000),('DIVIDER',7000,10250),('CONVERT',10250,13400),('PHASE',13400,17600),('UNDIV-A',17600,27000),('GAP+UNDIV-B',27000,33500),('UN-PRE/EXT',33500,49500),('UNROOT',49500,53250),('UNNORM',53250,len(ops))]
print('k in',sys.argv[1])
for nm,a,b in st:
    w=wd[a:b]; print('  %-12s max %d  ops@37 %5d @36 %5d @35 %5d'%(nm,w.max(),(w==37).sum(),(w==36).sum(),(w==35).sum()))
