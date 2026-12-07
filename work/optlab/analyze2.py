import numpy as np
from lib import *
Ms,ev,V=load_M()
print('trace M',ev.sum(), 'sum ev>0', ev[ev>0].sum())
for name,(U,W) in [('public',load_public()),('adam8',load_adam('8_143_44'))]:
    U=normalize(U); R,B,C=W.shape
    pn=1/np.sum(U**4,axis=2)
    print('==',name,'PN hist', np.histogram(pn,bins=[1,1.2,1.6,2.2,3,5,10,80])[0])
    srt=np.sort(U**2,axis=2)[:,:,::-1]
    print(' top1 weight quantiles',np.quantile(srt[:,:,0],[.1,.25,.5,.75,.9]).round(3))
    print(' top1+2 weight quantiles',np.quantile(srt[:,:,0]+srt[:,:,1],[.1,.25,.5,.75,.9]).round(3))
    print(' top1..4 weight quantiles',np.quantile(srt[:,:,:4].sum(2),[.1,.25,.5,.75,.9]).round(3))
    # per group: number of distinct dominant orbitals
    for r in range(min(R,3)):
        dom=np.argmax(U[r]**2,axis=1)
        print(f' g{r}: distinct dominant orbs {len(set(dom))}; vectors with top1>0.9: {(srt[r,:,0]>0.9).sum()}; vectors top2>0.9 {( (srt[r,:,0]+srt[r,:,1])>0.9).sum()}')
    # weight norm per vector
    wn=np.linalg.norm(W,axis=2)
    print(' |w_b| quantiles',np.quantile(wn,[.1,.5,.9]).round(3))
