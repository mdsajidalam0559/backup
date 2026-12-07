"""Cost model for word changes (public weights, KKT multipliers y): L = df + y.dg, first order (grad_u) + second
order (q1 e1-term, q2 e2-term). bitweight[b,a,w,bit] for the greedy; predict(Wn) value-level."""
import sys,numpy as np
sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/data/verifiers')
from dfthcsos.scoreinfra import dfthc_math as DM
_s=np.load('sens.npz'); _s2=np.load('sens2.npz'); Y=_s['y']; G=np.load('grad_u.npy')
_z=np.load('/home/sajid/Work/google_quantum_ai/work/v10/stage/dfthcsos/submission.npz'); EDGES=_z['tree_edges']
T=np.load('table_words.npy')
lin=_s['cost'][0]+np.tensordot(Y,_s['cost'][1:],axes=(0,0))       # 1219 x 75 x 5
quad=Y[0]*_s2['q1']+Y[1]*_s2['q2']
def bitweight():
    w=np.abs(lin)+quad                       # conservative
    w[:76]=1e9                               # never touch one-body vectors
    return w.reshape(1219,15,5,5).transpose(1,0,2,3)   # batch, address, word, bit
def uvec(W):
    aw=W.transpose(1,0,2).reshape(1219,75); u=DM.reconstruct_u_vectors(aw/64.0,EDGES); return u/np.linalg.norm(u,axis=1,keepdims=True)
def predict(Wn):
    """first-order (exact du) + diagonal second-order estimate of df + y.dg"""
    u0=uvec(T); u1=uvec(Wn); du=u1-u0
    l=np.einsum('kan,an->k',G,du); first=l[0]+Y@l[1:]
    a=_s2['a_rb']; dot=(u1*u0).sum(1)[76:]
    q1=(a**2*2*(1-dot**2)).sum()/0.02**2
    return dict(first=float(first),g1_lin=float(l[1]),g2_lin=float(l[2]),q1=float(q1),est=float(first+Y[0]*q1))
