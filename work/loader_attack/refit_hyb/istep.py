"""Iterated careful steps: projected descent of lambda_eff tangent to the 3 gates + Gauss-Newton restore onto
targets (e1,e2 at 0.02-5e-12 Ha, gap at floor+~1.2e-11), line search, repeat. Saves state_istep.npz (best feasible)."""
import os
import sys
import numpy as np
sys.argv = ['opt.py', '0']
import opt  # noqa: E402
from opt import fg_all, restore, x0, save, log  # noqa: E402

x = x0.copy()
if os.path.exists('state_istep.npz'):
    x = np.load('state_istep.npz')['x']
    log('resume from state_istep.npz')
x, f, g = restore(x)
log(f'istep start f={f:.12f} g={g} feasible={(g <= 0).all()}')
best = (f, x, g) if (g <= 0).all() else (np.inf, x, g)
amax = float(os.environ.get('AMAX', '1e-6'))
for it in range(int(os.environ.get('NIT', '40'))):
    xb = best[1]
    f0, g0, (gf, g1, g2, g3) = fg_all(xb)
    free = xb > 0
    J = np.stack([g1, g2, g3]) * free
    gff = gf * free
    y, *_ = np.linalg.lstsq(J.T, gff, rcond=None)
    pd = -(gff - J.T @ y)
    improved = False
    for a in [amax * 4, amax * 2, amax, amax / 2, amax / 8, amax / 64]:
        xn = np.maximum(xb + a * pd, 0.0)
        xn, fn, gn = restore(xn)
        if (gn <= 0).all() and fn < best[0] - 1e-13:
            best = (fn, xn, gn)
            amax = a
            improved = True
            break
    log(f'it {it}: f={best[0]:.12f} a={amax:.1e} improved={improved} |pd|={np.linalg.norm(pd):.3e} g={best[2]}')
    save(best[1], 'istep')
    if not improved:
        amax /= 16
        if amax < 1e-14:
            break
