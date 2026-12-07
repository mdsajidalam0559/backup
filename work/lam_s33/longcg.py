"""Long unpreconditioned CG on the AL Hessian (free vars) at the v10 point; at checkpoints report model decrease and true projected line search."""
import os, sys, time, numpy as np, torch
import alp
from alp import *
MUV = float(sys.argv[2]) if len(sys.argv) > 2 else 1e4
x = torch.tensor(pack(FM.w0, FM.W0 + FM.w0.sum(1)))
y = torch.tensor(Y0); mu = torch.tensor([MUV] * 3)
def fun(v):
    f, g = evalx(v)
    return f + (0.5 * mu * torch.clamp(g + y / mu, min=0) ** 2 - y ** 2 / (2 * mu)).sum()
xr = x.clone().requires_grad_(True); L = fun(xr); g, = torch.autograd.grad(L, xr, create_graph=True); gd = g.detach()
EPS = float(os.environ.get('EPSACT', '0'))
free = ~((x <= EPS) & (gd >= 0)) if EPS == 0 else (x > EPS)      # EPSACT>0: only clearly-positive variables are free (face Newton)
r = -gd * free; print('L0 %.12f |r| %.3e nfree %d' % (L.item(), r.norm(), free.sum()), flush=True)
def hvp(v):
    hv, = torch.autograd.grad(g, xr, grad_outputs=v, retain_graph=True); return hv * free
d = torch.zeros_like(x); p = r.clone(); rr = (r * r).sum(); t = time.time(); N = int(sys.argv[1]); L0 = L.item()
for k in range(1, N + 1):
    Hp = hvp(p); pHp = (p * Hp).sum()
    if pHp <= 0: print('neg curvature at', k, pHp.item()); break
    a = rr / pHp; d = d + a * p; r = r - a * Hp; rr2 = (r * r).sum(); p = r + (rr2 / rr) * p; rr = rr2
    if k in (30, 100, 300, 1000, 3000, 6000, 10000, 15000, 20000, 30000, 40000) or k == N:
        q = -0.5 * (d * (-gd * free)).sum().item() - 0.5 * (d * r).sum().item()      # model value m(d) = -1/2 d.(b + r_k)
        out = []
        with torch.no_grad():
            for al in (1.0, 0.3, 0.1, 0.03, 0.01):
                xn = torch.clamp(x + al * d, min=0); f, gg = evalx(xn)
                out.append('a=%g dPhi=%.3e est=%.10f' % (al, fun(xn).item() - L0, f.item() + float(Y0 @ gg.numpy())))
        print(f'cg {k}: |res|={rr.sqrt().item():.2e} model dPhi={q:.3e} |d|={d.norm().item():.3e} minslack={(x + d)[free].min().item():.2e} nneg={int(((x + d) < 0).sum())} | ' + ' ; '.join(out) + f' {time.time() - t:.0f}s', flush=True)
        torch.save(d, f'runs/longcg_d_{k}.pt')
