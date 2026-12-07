import numpy as np, lib
from lib import *
Ms,ev,V=load_M()
U,W=load_public(); Uf=normalize(U.reshape(-1,N)); A=amat(Uf); S=A@Ms@A.T
idx=np.arange(len(Uf))
while len(idx)>858:
    G=(Uf[idx]@Uf[idx].T)**2; D=np.linalg.inv(G+1e-10*np.eye(len(idx))); Ss=S[np.ix_(idx,idx)]
    DS=D@Ss; DSD=DS@D; d=np.diag(D)
    cost=2*np.diag(DS@DSD)/d-(np.diag(DSD)/d)**2
    idx=np.delete(idx,np.argsort(cost)[:min(2,len(idx)-858)])
np.savez('pub858.npz',U=Uf[idx])
