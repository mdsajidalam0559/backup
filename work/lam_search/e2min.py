"""min e2 over w only (fast model). e2min.py TAG noise seed iters [mode]. mode: add (w+noise*rms*randn), mul, rand (fresh random scaled)."""
import sys, os, time, numpy as np, torch
from scipy.optimize import minimize
from fast import Fast
torch.set_num_threads(2)
FM = Fast(); R, B, C = FM.R, FM.B, FM.C
tag, noise, seed, iters = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
mode = sys.argv[5] if len(sys.argv) > 5 else 'add'
rng = np.random.default_rng(seed)
w0 = FM.w0
if mode == 'add': x = w0 + noise * w0.std() * rng.standard_normal(w0.shape)
elif mode == 'rand': x = noise * w0.std() * rng.standard_normal(w0.shape)
elif mode == 'file': x = np.load(sys.argv[6])
def e2(xv):
    w = torch.tensor(xv.reshape(R, B, C), requires_grad=True)
    KW = torch.bmm(FM.Kc, w).permute(1, 0, 2).reshape(R, B, R * C)
    Y = torch.bmm(w.transpose(1, 2), KW)
    v = (Y * Y).sum() - 2 * (torch.einsum('rab,rbc->rac', FM.Nr, w) * w).sum() + FM.M2
    g, = torch.autograd.grad(v, w)
    return v.item() * 1e4, g.numpy().ravel() * 1e4
x = x.ravel(); t = time.time(); done = 0
os.makedirs('runs', exist_ok=True)
while done < iters:
    res = minimize(e2, x, jac=True, method='L-BFGS-B', options=dict(maxiter=500, maxcor=40, ftol=0, gtol=0, maxfun=10**6))
    x = res.x; done += res.nit
    print(f'{tag} it {done} e2 = {np.sqrt(max(res.fun,0) / 1e4) * 1e3:.6f} mHa  {time.time() - t:.0f}s', flush=True)
    np.save(f'runs/e2min_{tag}.npy', x.reshape(R, B, C))
    if res.nit < 5: break
