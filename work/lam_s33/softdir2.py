"""As softdir.py but direction projected (in the P^{-1} metric) onto the tangent space of the three constraints."""
import os, sys, numpy as np, torch
os.environ['RIDGE'] = sys.argv[1] if len(sys.argv) > 1 else '1e-6'
import alp
from alp import *
x = torch.tensor(pack(FM.w0, FM.W0 + FM.w0.sum(1)))
y = torch.tensor(Y0); mu = torch.tensor([1e4, 1e4, 1e4])
def fun(v):
    f, g = evalx(v)
    return f + (0.5 * mu * torch.clamp(g + y / mu, min=0) ** 2 - y ** 2 / (2 * mu)).sum()
xr = x.clone().requires_grad_(True); f, gc = evalx(xr)
gf, = torch.autograd.grad(f, xr, retain_graph=True)
J = torch.stack([torch.autograd.grad(gc[i], xr, retain_graph=True)[0] for i in range(3)])
free = ~((x <= 0) & ((gf + (y[:, None] * J).sum(0)) >= 0))
alp.state['y2'] = Y0[1]; prep(x, free)
Jf = J * free
# multipliers refit by P^{-1}-weighted least squares
PJ = torch.stack([precond(Jf[i], free) for i in range(3)])
A = Jf @ PJ.T
z0 = precond(-gf * free, free)
lam = torch.linalg.solve(A, Jf @ z0)           # d = z0 - PJ^T lam, J d = 0
d = z0 - PJ.T @ lam
rl = (-gf * free) - Jf.T @ lam                 # Lagrangian residual with these multipliers
print('multipliers', lam.numpy(), '|rl| %.3e' % rl.norm(), 'decrement rl.d/2 = %.3e' % (0.5 * (rl * d).sum()), '|d| %.3e' % d.norm(), 'J d', (Jf @ d).numpy())
L0 = fun(x).item()
with torch.no_grad():
    for al in [1e-3, 1e-2, 0.03, 0.1, 0.3, 1.0, 3.0]:
        xn = torch.clamp(x + al * d, min=0); f, gg = evalx(xn)
        print('alpha %.0e' % al, 'dPhi = %.3e' % (fun(xn).item() - L0), 'f=%.10f' % f.item(), 'est=%.10f' % (f.item() + float(Y0 @ gg.numpy())), 'g=', gg.numpy(), 'nclamped', int(((x + al * d) < 0).sum()))
torch.save(d, 'runs/softdir_d.pt')
