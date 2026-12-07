"""At the v10 point: Lagrangian gradient r (free vars), GN-preconditioned Newton decrement, and projected line search along z=P^{-1}r."""
import os, sys, numpy as np, torch
os.environ['RIDGE'] = sys.argv[1] if len(sys.argv) > 1 else '1e-6'
import alp
from alp import *
x = torch.tensor(pack(FM.w0, FM.W0 + FM.w0.sum(1)))
y = torch.tensor(Y0); mu = torch.tensor([1e4, 1e4, 1e4])
def fun(v):
    f, g = evalx(v)
    return f + (0.5 * mu * torch.clamp(g + y / mu, min=0) ** 2 - y ** 2 / (2 * mu)).sum()
xr = x.clone().requires_grad_(True); L = fun(xr); g, = torch.autograd.grad(L, xr)
free = ~((x <= 0) & (g >= 0)); r = -g * free
alp.state['y2'] = Y0[1]; prep(x, free)
z = precond(r, free)
print('L0 %.12f |r| %.3e  r.z %.3e  (GN decrement ~ r.z/2 = %.3e)  |z| %.3e' % (L.item(), r.norm(), (r * z).sum(), 0.5 * (r * z).sum(), z.norm()))
with torch.no_grad():
    for d, name in ((z, 'precond'), (r, 'grad')):
        for al in [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]:
            xn = torch.clamp(x + al * d, min=0); f, gg = evalx(xn)
            print(name, 'alpha %.0e' % al, 'dL = %.3e' % (fun(xn).item() - L.item()), 'f=%.10f' % f.item(), 'g=', gg.numpy())
