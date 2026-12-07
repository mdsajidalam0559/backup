import sys, numpy as np
sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
from invsqrt import verify_submission_invsqrt as V
W='/home/sajid/Work/google_quantum_ai/work/rot37'
ph=np.concatenate([np.load(f'{W}/full_{i}.npz')['phase'] for i in range(4)])
spec=V.ProblemSpecInvSqrt.for_n_p(V.N_P)
xs=np.arange(1,spec.max_x+1,dtype=np.uint64)
tgt,tol=V.reference_values(spec,xs)
e=(ph-tgt).view(np.int64).astype(np.float64); tol=tol.astype(np.float64)
r=e/tol; m=tol-np.abs(e)
i=np.argmin(m); print('min margin',m.min(),'at x',i+1,'ratio there',r[i],'max |ratio|',np.abs(r).max(),'at',np.argmax(np.abs(r))+1)
x=xs.astype(np.int64); lg=np.floor(np.log2(x)).astype(np.int64); k=(21-lg)//2
for kv in range(11):
    s=k==kv; print('k',kv,'n',s.sum(),'max|r| %.4f'%np.abs(r[s]).max(),'mean r %+.4f'%r[s].mean(),'std %.4f'%r[s].std(),'min margin %.3e'%m[s].min())
