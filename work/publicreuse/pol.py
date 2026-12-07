import numpy as np, torch, sys, time
import gp_copy as gp, lib
torch.set_num_threads(2)
Ms,ev,V=lib.load_M(); ref=gp.Refiner(Ms,ev,V,'cpu')
groups=gp.load(sys.argv[1]); evals=int(sys.argv[2]); print('start',gp.shape_str(groups),gp.exact_err(groups,Ms),flush=True)
Us=[torch.tensor(gp.unit(U),requires_grad=True) for U,_ in groups]; Ws=[torch.tensor(W,requires_grad=True) for _,W in groups]
o=torch.optim.LBFGS(Us+Ws,lr=1,max_iter=50,history_size=100,line_search_fn='strong_wolfe',tolerance_grad=1e-14,tolerance_change=1e-16)
n=[0]; t=time.time()
while n[0]<evals:
    def cl():
        o.zero_grad(); l=ref.loss(Us,Ws); l.backward(); n[0]+=1; return l
    for _ in range(4): l=o.step(cl)
    g=[(gp.unit(U.detach().numpy()),W.detach().numpy()) for U,W in zip(Us,Ws)]
    print(f'evals {n[0]} exact err {gp.exact_err(g,Ms):.3f} t={time.time()-t:.0f}',flush=True)
    gp.save(sys.argv[3],g)
