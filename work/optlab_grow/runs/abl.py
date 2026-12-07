import numpy as np, time, torch, sys
sys.path.insert(0,'.')
import lib, grow_prune as gp
torch.set_num_threads(1)
Ms,ev,V=lib.load_M()
print('|M|',np.linalg.norm(Ms))
for f in ['runs/pub_5_143_90/stage_grown.npz','runs/gp8/stage_grown.npz']:
    g=gp.load(f); print(f, gp.shape_str(g), gp.exact_err(g,Ms))
    for k in (5,15):
        for mode in ('mass','obs','obsw'):
            new=[gp.prune_vectors(U,W,k,mode=mode)[:2] if len(U)>143 else (U,W) for U,W in g]
            e0=gp.exact_err(new,Ms); _,e1=gp.weight_sweeps(new,Ms,1)
            print(f'  k={k} {mode}: after prune {e0:.2f}  after 1 sweep {e1:.2f}',flush=True)
# precision / speed
g=gp.load('runs/pub_5_143_90/stage_grown.npz')
ref=gp.Refiner(Ms,ev,V,'cpu')
for dt,form in ((torch.float64,'gram'),(torch.float64,'direct'),(torch.float32,'gram'),(torch.float32,'direct')):
    Us=[torch.tensor(gp.unit(U),dtype=dt,requires_grad=True) for U,_ in g]; Ws=[torch.tensor(W,dtype=dt,requires_grad=True) for _,W in g]
    t=time.time()
    for i in range(3):
        l=ref.loss(Us,Ws,dt,form); gr=torch.autograd.grad(l,Us+Ws)
    dtm=(time.time()-t)/3
    gv=torch.cat([x.double().flatten() for x in gr])
    if form=='gram' and dt==torch.float64: g0=gv
    print(dt,form,'loss',float(l),'err mHa',1e3*max(float(l),0)**.5,'grad rel err',float((gv-g0).norm()/g0.norm()),'s/eval',dtm,flush=True)
