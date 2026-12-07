import numpy as np, torch
import rlib
from rlib import N
from decode import decode_batch
torch.set_num_threads(6)
ctx = rlib.Ctx(need_ref=False)
z = np.load(rlib.ROOT/'work/optlab_grow/runs/trim_8_129_44/stage_grown.npz')
U=z['U'].reshape(-1,N); w=z['W']; R,B,C=w.shape; A=N+R*B
U=U/np.linalg.norm(U,axis=1,keepdims=True)
th=rlib.gauge_fix(rlib.angles_from_vectors(U,ctx.edges),ctx.tree,rlib.helper_target(A)[N:])
m=rlib.TorchModel(ctx,R,B,C); W=torch.tensor(w)
for k in [14, 8, 3, 0]:
    cols=list(range(5*k,5*k+5))
    h=m.gn_diag(torch.tensor(th),W,cols)
    tf=np.zeros((A,5)); tf[N:]=th[:,cols]; hf=np.zeros((A,5)); hf[N:]=h
    act=np.zeros(A,bool); act[N:]=True
    for coded in [False, True]:
        wk=decode_batch(tf,hf,act,rlib.helper_target(A)[:,cols],coded=coded)[N:]
        t2=th.copy(); t2[:,cols]=wk/128
        d=((wk-th[:,cols]*128+128)%256)-128
        pred=(0.5*h*(d/128)**2).sum()
        print(f'batch {k} coded={coded}: err {m.err(torch.tensor(t2),W)*1e3:.3f}  |d| LSB p50 {np.median(abs(d)):.2f} max {abs(d).max():.2f}; predicted dE2 {pred:.3e} actual dE2 {m.err(torch.tensor(t2),W)**2-m.err(torch.tensor(th),W)**2:.3e}')
    # pure float rounding w/o helper
    t2=th.copy(); t2[:,cols]=np.round(th[:,cols]*128)/128
    print(f'   plain nearest: {m.err(torch.tensor(t2),W)*1e3:.3f}')
