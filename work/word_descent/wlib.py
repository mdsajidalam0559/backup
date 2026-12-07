"""Helpers: words, tree, live mask."""
import numpy as np
ROOT='/home/sajid/Work/google_quantum_ai'
def load(p):
    z=np.load(p); return {k:np.array(z[k]) for k in z.files}
def live_mask(words, edges):
    """live[a,j] = parent amplitude nonzero before rotation j (exact zero test in float like the tree)."""
    n,J=words.shape
    v=np.zeros((n,J+1)); v[:,0]=1
    live=np.zeros((n,J),bool)
    th=np.pi*words/64.0
    for j,(p,c) in enumerate(edges):
        pv=v[:,p].copy(); cv=v[:,c].copy()
        live[:,j]=pv!=0
        cs=np.cos(th[:,j]); sn=np.sin(th[:,j])
        # exact zeros for multiples of pi/2
        wj=words[:,j]%128
        cs=np.where(wj%64==32,0.0,cs); sn=np.where(wj%64==0,0.0,sn)
        v[:,p]=cs*pv-sn*cv; v[:,c]=sn*pv+cs*cv
    return live
