"""Loader analysis helpers: parse kickmix text, truth-table simulate on reachable states."""
import sys, numpy as np
ROOT="/home/sajid/Work/google_quantum_ai"
sys.path[:0]=[f"{ROOT}/data/verifiers"]
import kickmix as km
NV=1219
STAGE=f"{ROOT}/work/v6/stage/dfthcsos"

def parse(c):
    ops=[]
    for l in str(c).splitlines():
        t=l.split()
        if t[0] in ('APPEND_TO_REGISTER','REGISTER'): continue
        cond=None
        if 'if' in t:
            i=t.index('if'); cond=t[i+1]; t=t[:i]
        args=[int(x[1:]) for x in t[1:]]
        ops.append((t[0],args,cond,l))
    return ops

def load(k, d=STAGE):
    return km.Circuit.from_file(f"{d}/angle_k_{k}.kmb")

_words=None
def words(d=STAGE):
    """(15,1219,5) register content after loader k (as loaded by the family in d)."""
    global _words
    if _words is None:
        from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
        fam=[load(k,d) for k in range(15)]
        w,lay,t=recover_words_from_circuits(fam,num_vectors=NV,num_angles=75,shots_per_address=1,seed=1)
        _words=w.reshape(NV,15,5).transpose(1,0,2).copy()
    return _words

def states(k, W):
    """columns: forward (address a, input batch k-1) then reverse (address a, input batch k)."""
    a=np.arange(NV)
    zin_f = W[k-1] if k>0 else np.zeros((NV,5),int)
    zin_r = W[k]
    A=np.concatenate([a,a]); Z=np.concatenate([zin_f,zin_r])
    Zout=np.concatenate([W[k], zin_f])
    return A,Z,Zout

def init_bits(nq, A, Z, brot=7):
    S=len(A); v=np.zeros((nq,S),bool)
    for i in range(11): v[i]=(A>>i)&1
    for j in range(5):
        for b in range(brot): v[11+j*brot+b]=(Z[:,j]>>b)&1
    return v

def simulate(ops, v, trace=None):
    """Classical simulation; HMR treated as reset (fix-ups assumed correct). trace(i,op,v) called before each op."""
    for i,(g,a,cond,l) in enumerate(ops):
        if trace: trace(i,g,a,v)
        if cond is not None and g not in ("Z","CZ","CCZ"): raise RuntimeError("conditioned op "+l)
        if g=='CX': v[a[1]]^=v[a[0]]
        elif g=='CCX': v[a[2]]^=v[a[0]]&v[a[1]]
        elif g=='X': v[a[0]]^=True
        elif g=='SWAP': v[[a[0],a[1]]]=v[[a[1],a[0]]]
        elif g=='CSWAP':
            m=v[a[0]]; x=v[a[1]].copy(); y=v[a[2]].copy(); v[a[1]]=np.where(m,y,x); v[a[2]]=np.where(m,x,y)
        elif g in ('HMR','MR','R'): v[a[0]]=False
        elif g in ('CZ','Z','CCZ','H','S'): pass
        else: raise RuntimeError(l)
    return v

def anf(tt):
    """Moebius transform of a length-2^n bool truth table -> ANF coefficient vector."""
    f=tt.astype(np.uint8).copy(); n=f.size.bit_length()-1
    for i in range(n):
        f=f.reshape(-1,2,1<<i); f[:,1,:]^=f[:,0,:]; f=f.reshape(-1)
    return f.astype(bool)

def anf_str(tt, names=None):
    c=anf(tt); ms=np.nonzero(c)[0]
    def mon(m):
        if m==0: return '1'
        return ''.join(f"a{i}" if names is None else names[i] for i in range(11) if m>>i&1)
    return '+'.join(mon(m) for m in ms) if len(ms) else '0'

def full_init(nq):
    """all 2048 addresses, z=0"""
    A=np.arange(2048); v=np.zeros((nq,2048),bool)
    for i in range(11): v[i]=(A>>i)&1
    return v
