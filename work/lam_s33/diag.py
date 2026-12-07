import numpy as np, time, torch
import model as MM
MM.SRC='/home/sajid/Work/google_quantum_ai/work/v10/stage/dfthcsos/submission.npz'
m=MM.Model(MM.SRC)
w=m.w0; W=m.W0; R,B,C=w.shape
print(m.metrics_np(w,W))
wB=W+w.sum(1)
M=np.concatenate([w,wB[:,None,:]],1)
l1=np.abs(M).sum(1)
for r in range(R):
    G=M[r]@M[r].T
    sv=np.linalg.svd(M[r],compute_uv=False)
    print(r,'sum s^2 %.4f  entryL1(G) %.4f  ratio %.4f  nuc %.4f  sv min/max %.3e %.3e nnz/col %.1f'%((l1[r]**2).sum(),np.abs(G).sum(),(l1[r]**2).sum()/np.abs(G).sum(),0,sv.min(),sv.max(),(M[r]!=0).sum(0).mean()))
mt=m.metrics_t(torch.tensor(w),torch.tensor(W))
ev=mt['ev'].numpy(); print('sum|ev|',np.abs(ev).sum(),'neg',(ev<0).sum(),'min|ev|',np.abs(ev).min(),'Lam',mt['Lam'].item(),'gap',mt['gap'].item(), '0.5W^2',0.5*(W**2).sum(), 'sum|ev|-sum ev',(np.abs(ev)-ev).sum())
t=time.time()
wt=torch.tensor(w,requires_grad=True); Wt=torch.tensor(W,requires_grad=True)
r=m.metrics_t(wt,Wt); (r['leff']+r['e1sq']+r['e2sq']).backward(); print('fg time',time.time()-t)
# column structure: sorted col l1 for r=0 and row sparsity
print(np.sort(l1[0]).round(3))
print('rows(b) nnz for r=0', np.sort((w[0]!=0).sum(1)))
print('wB/col l1', np.abs(wB[0]).round(3)[:12], 'sign patterns: same-sign cols', [(int((M[r]>0).sum()),int((M[r]<0).sum())) for r in range(R)])
