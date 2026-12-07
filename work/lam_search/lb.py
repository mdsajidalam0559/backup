"""Gauge-free lower bound: replace Lam2 = .25 sum_c ||m_c||_1^2 by .25 sum_ij (sqrt(G~_ij^2+eps^2)-eps) <= .25||G~||_1 <= Lam2.
Minimise over (w, wB) with AL on the three gates."""
import sys, os, time, numpy as np, torch
from scipy.optimize import minimize
from fast import Fast, G_FLOOR
torch.set_num_threads(3)
FM = Fast(); R, B, C = FM.R, FM.B, FM.C; nw = R * B * C
EPS = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-5
OUTER = int(sys.argv[2]) if len(sys.argv) > 2 else 10
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 500
def ev(xt):
    w = xt[:nw].reshape(R, B, C); wB = xt[nw:].reshape(R, C); W = wB - w.sum(1)
    r = FM.parts(w, W)
    Mx = torch.cat([w, wB[:, None, :]], 1)
    G = torch.bmm(Mx, Mx.transpose(1, 2))
    lam2 = 0.25 * (torch.sqrt(G * G + EPS ** 2) - EPS).sum()
    Lam = r['ev'].abs().sum() + lam2
    f = torch.sqrt(r['gap'] * (2 * Lam - r['gap']))
    g = torch.stack([r['e1sq'] / 4e-4 - 1, r['e2sq'] / 4e-4 - 1, G_FLOOR - r['gap']])
    return f, g, r['leff']
x = np.concatenate([FM.w0.ravel(), (FM.W0 + FM.w0.sum(1)).ravel()])
if os.path.exists('lb_state.npz') and len(sys.argv) > 4: x = np.load('lb_state.npz')['x']
y = np.array([0.18156615, 5.85853724, 5.48313283]); mu = np.full(3, 1e4)
with torch.no_grad(): f, g, le = ev(torch.tensor(x))
print(f'start relaxed f={f.item():.8f} true leff={le.item():.8f} g={g.numpy()}', flush=True)
for o in range(OUTER):
    yt, mut = torch.tensor(y), torch.tensor(mu)
    def fun(xv):
        xt = torch.tensor(xv, requires_grad=True)
        f, g, _ = ev(xt)
        L = f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
        gr, = torch.autograd.grad(L, xt); return L.item(), gr.numpy()
    t = time.time()
    res = minimize(fun, x, jac=True, method='L-BFGS-B', options=dict(maxiter=ITERS, maxcor=30, ftol=1e-15, gtol=1e-10, maxfun=int(ITERS * 1.3)))
    x = res.x
    with torch.no_grad(): f, g, le = ev(torch.tensor(x))
    g = g.numpy()
    print(f'outer {o}: relaxed f={f.item():.8f} est-feas {f.item() + y @ g:.8f} true leff(this gauge)={le.item():.6f} g={g} y={y} nit={res.nit} {time.time() - t:.0f}s', flush=True)
    y = np.maximum(0, y + mu * g)
    np.savez('lb_state.npz', x=x, y=y)
