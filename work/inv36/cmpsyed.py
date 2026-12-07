import sys, numpy as np
sys.path.insert(0,'/home/sajid/Work/google_quantum_ai/tools'); sys.path.insert(0, '/home/sajid/Work/google_quantum_ai/data/verifiers')
import invsqrt_rows as M
from invsqrt import verify_submission_invsqrt as V
W='/home/sajid/Work/google_quantum_ai/work/rot37'
ph=np.concatenate([np.load(f'{W}/full_{i}.npz')['phase'] for i in range(4)])
spec=V.ProblemSpecInvSqrt.for_n_p(V.N_P)
xs=np.arange(1,spec.max_x+1,dtype=np.uint64)
tgt,tol=V.reference_values(spec,xs)
tolf=tol.astype(np.float64)
er=(ph-tgt).view(np.int64).astype(np.float64)/tolf
x=xs.astype(np.int64)
for last in (35,34,33,30,28,26):
    w=M.phase_word(x,last).astype(np.uint64)
    ps=(w<<np.uint64(27))  # 37-bit word -> 64-bit units
    es=(ps-tgt).view(np.int64).astype(np.float64)/tolf
    print(last,'syed max|r| %.4f'%np.abs(es).max(),'corr with rithvik %.4f'%np.corrcoef(es,er)[0,1],'max|diff| %.4f'%np.abs(es-er).max())
