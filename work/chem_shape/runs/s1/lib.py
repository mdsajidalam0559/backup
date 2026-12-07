import numpy as np
N=76
iu=np.triu_indices(N)
P=len(iu[0])
sqrt2=np.where(iu[0]==iu[1],1.0,np.sqrt(2))
def load_M():
    import os; d=np.load(os.environ.get('OPTLAB_MS', '/home/sajid/Work/google_quantum_ai/work/optlab/Ms.npz'))
    return d['Ms'],d['ev'],d['V']
def amat(U):
    # U (...,B,N) normalized -> (...,B,P)
    return U[...,iu[0]]*U[...,iu[1]]*sqrt2
def normalize(U):
    return U/np.linalg.norm(U,axis=-1,keepdims=True)
def factors(U,W):
    # U (R,B,N), W (R,B,C) -> F (P, R*C)
    A=amat(normalize(U))  # R,B,P
    F=np.einsum('rbp,rbc->prc',A,W)
    return F.reshape(P,-1)
def err(F,Ms):
    G=F.T@F
    return np.sqrt(max(np.sum(G*G)-2*np.sum(F*(Ms@F))+np.sum(Ms*Ms),0))
def load_public():
    import os; st=np.load(os.environ.get('OPTLAB_PUBLIC', '/home/sajid/Work/google_quantum_ai/work/chem/public/state.npz'))
    w=st['w'];R,B,C=w.shape
    U=st['vectors'][N:].reshape(R,B,N).astype(np.float64)
    return U,w.astype(np.float64)
def load_adam(tag):
    d=np.load(f'/home/sajid/Work/google_quantum_ai/runs/kaggle_chem_shapes_v2/shape_{tag}.npz')
    return d['U'].astype(np.float64),d['W'].astype(np.float64)
