import sys,os; sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/work/loader_attack')
from lib import *
H='/home/sajid/Work/google_quantum_ai/work/loader_attack/s5'
W=np.load(f'{H}/../s4/table_words15.npy')
OUT30=[j*7+b for j in range(5) for b in range(6)]
def rk(M):
    M=np.array(M,dtype=np.uint8)%2
    if M.size==0: return 0
    from gf2 import pack, Basis
    B=Basis(); r=0
    for v in pack(M.astype(bool)):
        if B.add(v,0): r+=1
    return r
def lowpart(x):
    """operand on NV addrs -> y in F^7 (rows l=1..7 minus l=0 at h=0)"""
    return np.array([x[l]^x[0] for l in range(1,8)],np.uint8)
def highpart(x):
    """A(h) for h=0..152 normalised A(0)=0 (uses l=0)"""
    return np.array([x[8*h]^x[0] for h in range(153)],np.uint8)
def plane_key(a,b):
    if not a.any() or not b.any() or (a==b).all(): return None
    vs=sorted([tuple(a),tuple(b),tuple(a^b)]); return tuple(vs)
def Dk(k):
    return W[k]^(W[k-1] if k else 0)
def out_tt(k):
    """30 x NV output truth tables (bits 0..5 of each word of Dk)"""
    D=Dk(k); return np.array([((D[:,j]>>b)&1) for j in range(5) for b in range(6)],np.uint8)
def mixed_tensor(k, F=None):
    """30 x 7 x 151 : M[o,l,h] = F(l,h)+F(0,h)+F(l,0)+F(0,0), l=1..7, h=1..151 (full blocks only, h<=151)"""
    if F is None: F=out_tt(k)
    M=F[:, :152*8].reshape(F.shape[0],152,8).transpose(0,2,1)
    return (M[:,1:,1:]^M[:,0:1,1:]^M[:,1:,0:1]^M[:,0:1,0:1]).astype(np.uint8)
