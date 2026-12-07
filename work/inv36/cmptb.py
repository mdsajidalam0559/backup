import sys, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from invsqrt import verify_submission_invsqrt as V
spec=V.ProblemSpecInvSqrt.for_n_p(V.N_P)
xs=np.arange(1,spec.max_x+1,dtype=np.uint64)
tgt,tol=V.reference_values(spec,xs); tolf=tol.astype(np.float64)
def err(W):
    ph=np.concatenate([np.load(f'{W}/full_{i}.npz')['phase'] for i in range(4)])
    return (ph-tgt).view(np.int64).astype(np.float64)/tolf
a=err('/home/sajid/Work/google_quantum_ai/work/rot37'); b=err('/home/sajid/Work/google_quantum_ai/work/tb_rot')
print('corr',np.corrcoef(a,b)[0,1],'max|diff|',np.abs(a-b).max(), 'tb max', np.abs(b).max())
x=xs.astype(np.int64); k=(21-np.floor(np.log2(x)).astype(np.int64))//2
for kv in range(4): s=k==kv; print(kv, np.corrcoef(a[s],b[s])[0,1])
