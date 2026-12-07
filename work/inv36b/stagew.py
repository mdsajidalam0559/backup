import os; os.environ['KS']='0,1,2,3,4,5,6,7,8,9,10'
import sem, ls2, numpy as np
ops=ls2.load(); xs=sem.sample(12000); xs=np.unique(np.concatenate([xs,np.arange(1,400)]))
sims=[ls2.LS(xs,mode=m,seed=sd) for m,sd in (('zero',0),('one',0),('rand',1),('rand',2))]
wd=np.zeros(len(ops)+1,int); tof=np.zeros(len(ops)+1,int)
for i,op in enumerate(ops):
    b=0
    for s in sims:
        s.step(op,i)
    wd[i]=sum(1 for w in range(37) if any(s.W[w] for s in sims))
    tof[i+1]=tof[i]+(op[0] in('CCX','CCZ','CSWAP'))
np.save('width_c.npy',wd)
st=[('NORM',0,750),('ROOT',750,2750),('ROOT-EXT (S~2^14 sqrt n)',2750,4300),('PRE-DIV',4300,7000),('DIVIDER',7000,10250),('CONVERT',10250,13400),('PHASE',13400,17600),('UNDIV-A',17600,27000),('GAP',27000,29000),('UNDIV-B',29000,33500),('UN-PRE/EXT',33500,49500),('UNROOT',49500,53250),('UNNORM',53250,len(ops))]
for nm,a,b in st:
    w=wd[a:b]; print('%-26s %6d-%6d static Tof %4d  max width %d  ops@37 %5d  ops@36 %5d  min %d'%(nm,a,b,tof[b]-tof[a],w.max(),(w==37).sum(),(w==36).sum(),w.min()))
