import sys; sys.argv=['opt.py','5e-12']
import numpy as np, opt
from opt import *
f,g,(gf,g1,g2,g3)=fg_all(x0)
print('f',f,'g',g)
# active-set aware KKT: free = x>0; for x==0 need reduced gradient >=0
free=x0>0
J=np.stack([g1,g2,g3]); 
y,*_=np.linalg.lstsq(J[:,free].T,-gf[free],rcond=None)
rg=gf+J.T@y
print('y',y,'|gf_free|',np.linalg.norm(gf[free]),'|res free|',np.linalg.norm(rg[free]),'min reduced grad at bound',rg[~free].min(),'n bound with rg<0',(rg[~free]<-1e-9).sum(), 'n free',free.sum(),len(x0))
# complementarity: both wp,wn zero -> w=0
print('sens: dlam/dT (per Ha) e1,e2:',2*y[0]/0.02,2*y[1]/0.02,' dlam/dgap',y[2])
print('reduced grad at bound: quantiles',np.quantile(rg[~free],[0,.01,.1,.5]))
np.save('y_kkt.npy',y)
