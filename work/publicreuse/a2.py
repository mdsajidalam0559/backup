import numpy as np, lib
from lib import *
Ms,ev,V=load_M()
U,W=load_public(); U=normalize(U); R,B,C=W.shape; A=amat(U)
Fs=[A[r].T@W[r] for r in range(R)]
# column-truncation cost of pooled pairs: drop smallest eigen-terms of X_r+X_s to rank 64
def tail(F,keep):
    mu=np.linalg.eigvalsh(F.T@F)[::-1]; return 1e3*np.sqrt((mu[keep:]**2).sum()), mu
for (r,s) in [(3,6),(2,5),(0,1),(4,7)]:
    F=np.concatenate([Fs[r],Fs[s]],1); t,mu=tail(F,64)
    print('pair',r,s,'rank88->64 direct cost mHa',round(t,2),' ->76:',round(tail(F,76)[0],2),'mu[0,43,63,87]',np.round(mu[[0,43,63,87]],4))
# OBS cost curve for pooled pair: model-level error of group after removing k vectors (LS transfer), no reopt
def obs_curve(Up,Wp,ks):
    Up=Up.copy(); Wp=Wp.copy(); out={}; A0=amat(Up); X0=A0.T@Wp; X0=X0@X0.T
    G=(Up@Up.T)**2; Gi=np.linalg.inv(G+1e-10*np.eye(len(Up))); k=0
    while k<max(ks):
        cost=(Wp**2).sum(1)/np.maximum(np.diag(Gi),1e-300); b=int(np.argmin(cost))
        Wp=Wp-np.outer(Gi[:,b],Wp[b])/Gi[b,b]; Gi=Gi-np.outer(Gi[:,b],Gi[b])/Gi[b,b]
        keep=np.arange(len(Up))!=b; Up=Up[keep]; Wp=Wp[keep]; Gi=Gi[np.ix_(keep,keep)]; k+=1
        if k%32==0: Gi=np.linalg.inv((Up@Up.T)**2+1e-10*np.eye(len(Up)))
        if k in ks:
            F=amat(Up).T@Wp; out[k]=1e3*np.linalg.norm(X0-F@F.T)
    return out
for (r,s) in [(3,6),(2,5)]:
    Up=np.concatenate([U[r],U[s]]); Wp=np.zeros((286,88)); Wp[:143,:44]=W[r]; Wp[143:,44:]=W[s]
    print('pair',r,s,'one-shot |dX| mHa after removing k:',{k:round(v,1) for k,v in obs_curve(Up,Wp,[15,30,45,60,75,90,105,120,143]).items()})
