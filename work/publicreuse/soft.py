"""Soft (penalty-ramped) pruning stage vs hard OBS prune. Start: teammate's merged+grown public state (15.47 mHa).
usage: soft.py k_per_group pen_evals polish_evals"""
import numpy as np, torch, sys, time, os
import gp_copy as gp, lib
torch.set_num_threads(2)
k=int(sys.argv[1]); pen_evals=int(sys.argv[2]); pol_evals=int(sys.argv[3])
Ms,ev,V=lib.load_M(); ref=gp.Refiner(Ms,ev,V,'cpu')
groups=gp.load('grown5.npz'); print('start',gp.shape_str(groups),gp.exact_err(groups,Ms),flush=True)
def select(U,W,k):
    U=gp.unit(U); W=W.copy(); idx=np.arange(len(U)); Gi=None; rem=[]
    for it in range(k):
        if it%16==0: Gi=np.linalg.inv(gp.gram(U))
        cost=(W**2).sum(1)/np.maximum(np.diag(Gi),1e-300); b=int(np.argmin(cost)); rem.append(idx[b])
        W=W-np.outer(Gi[:,b],W[b])/Gi[b,b]; Gi=Gi-np.outer(Gi[:,b],Gi[b])/Gi[b,b]
        keep=np.arange(len(U))!=b; U=U[keep]; W=W[keep]; Gi=Gi[np.ix_(keep,keep)]; idx=idx[keep]
    return np.array(rem)
sel=[select(U,W,k) if len(U)>143 else np.array([],int) for U,W in groups]
masks=[torch.zeros(len(U),1,dtype=torch.float64) for U,_ in groups]
for m,s in zip(masks,sel):
    if len(s): m[s]=1
def run(groups,lam,evals):
    Us=[torch.tensor(gp.unit(U),requires_grad=True) for U,_ in groups]; Ws=[torch.tensor(W,requires_grad=True) for _,W in groups]
    o=torch.optim.LBFGS(Us+Ws,lr=1,max_iter=50,history_size=100,line_search_fn='strong_wolfe',tolerance_grad=1e-14,tolerance_change=1e-16)
    n=[0]
    while n[0]<evals:
        def cl():
            o.zero_grad(); l=ref.loss(Us,Ws)
            if lam>0: l=l+lam*sum(((W*m)**2).sum() for W,m in zip(Ws,masks))
            l.backward(); n[0]+=1; return l
        o.step(cl)
    return [(gp.unit(U.detach().numpy()),W.detach().numpy()) for U,W in zip(Us,Ws)]
t=time.time()
lams=np.geomspace(1e-4,3e-1,6) if pen_evals>0 else []
for lam in lams:
    groups=run(groups,lam,pen_evals//len(lams))
    mass=sum(float(((W*m.numpy())**2).sum()) for (U,W),m in zip(groups,masks))
    print(f'lam {lam:.1e} err {gp.exact_err(groups,Ms):.3f} penalized mass {mass:.3e} t={time.time()-t:.0f}',flush=True)
# hard delete the selected rows with LS (OBS) weight transfer
new=[]
for (U,W),s in zip(groups,sel):
    if len(s):
        G=gp.gram(U); keep=np.setdiff1d(np.arange(len(U)),s)
        # LS refit of F on kept vectors: W_keep += G_kk^-1 G_ks W_s
        Wk=W[keep]+np.linalg.solve(G[np.ix_(keep,keep)],G[np.ix_(keep,s)]@W[s]); U=U[keep]; W=Wk
    new.append((U,W))
groups=new; e0=gp.exact_err(groups,Ms)
groups,e1=gp.weight_sweeps(groups,Ms,1)
print(f'after delete {gp.shape_str(groups)}: {e0:.3f}, after sweep {e1:.3f}',flush=True)
done=0
while done<pol_evals:
    groups=run(groups,0,min(100,pol_evals-done)); done+=100
    print(f'polish evals {done} err {gp.exact_err(groups,Ms):.3f} t={time.time()-t:.0f}',flush=True)
gp.save(f'soft_k{k}_p{pen_evals}.npz',groups)
