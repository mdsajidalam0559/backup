"""Restore e2 while holding lambda_eff and the gap fixed to first order (min-norm step with extra rows grad f, grad gap),
partial steps toward the target; e1 joins the active set when it is violated. Then the tangent-descent loop of istep
finishes. Start: hybrid point (our v6 W/H2_I on ozertuu's words)."""
import os
import sys
import numpy as np
sys.argv = ['opt.py', '0']
import opt  # noqa: E402,F401
from opt import x0, fg_all, save, log  # noqa: E402

TGT = np.array([-5e-10, -5e-10, -3e-12])
x = x0.copy()
if os.path.exists('state_rest2.npz'):
    x = np.load('state_rest2.npz')['x']
f, g, grads = fg_all(x)
frac = 0.5
for it in range(200):
    log(f'rest2 it {it}: f={f:.12f} g={g} frac={frac}')
    if (g <= 0).all():
        break
    gf, g1, g2, g3 = grads
    free = x > 1e-14
    rows = [g2 * free, gf * free]
    rhs = [frac * (TGT[1] - g[1]) if g[1] > 0 else 0.0, 0.0]
    rows.append(g3 * free)
    rhs.append(max(TGT[2] - g[2], 0.0) if g[2] > 0 else 0.0)
    if g[0] > TGT[0] * 0.5:
        rows.append(g1 * free)
        rhs.append(frac * (TGT[0] - g[0]))
    J = np.stack(rows)
    d = J.T @ np.linalg.solve(J @ J.T, np.array(rhs))
    a = 1.0
    viol = np.max(np.maximum(g - TGT, 0))
    while a > 1e-4:
        xn = np.maximum(x + a * d, 0.0)
        fn, gn, gr = fg_all(xn)
        if np.max(np.maximum(gn - TGT, 0)) < viol * (1 - 0.1 * a * frac):
            break
        a *= 0.5
    if a <= 1e-4:
        frac = max(frac / 2, 1e-3)
        continue
    x, f, g, grads = xn, fn, gn, gr
    save(x, 'rest2')
    if a == 1.0:
        frac = min(1.0, frac * 1.5)
ok = bool((g <= 0).all())
log(f'rest2 done f={f:.12f} g={g} ok={ok}')
if ok:
    save(x, 'istep')
