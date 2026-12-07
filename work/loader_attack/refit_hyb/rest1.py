"""Active-set Gauss-Newton restore: only violated gates (plus those within 2x target) are moved to their targets with a
min-norm step over the free variables; others stay inequalities. Start: hybrid point (our v6 W/H2_I, ozertuu words)."""
import sys
import numpy as np
sys.argv = ['opt.py', '0']
import opt  # noqa: E402,F401
from opt import x0, fg_all, save, log  # noqa: E402

TGT = np.array([-5e-10, -5e-10, -3e-12])
x = x0.copy()
f, g, grads = fg_all(x)
for it in range(60):
    act = (g > 2 * TGT) | np.array([False, True, True])   # e2 and gap always as equalities
    log(f'rest1 it {it}: f={f:.12f} g={g} active={act}')
    if (g <= 0).all() and (g[act] >= 6 * TGT[act]).all():
        break
    J = np.stack(grads[1:])[act]
    free = x > 1e-14
    Jf = J * free
    r = g[act] - TGT[act]
    d = -Jf.T @ np.linalg.solve(Jf @ Jf.T, r)
    a = 1.0
    while a > 1e-3:
        xn = np.maximum(x + a * d, 0.0)
        fn, gn, gr = fg_all(xn)
        if np.max(np.maximum(gn - TGT, 0)) < np.max(np.maximum(g - TGT, 0)) * 0.999:
            break
        a *= 0.5
    x, f, g, grads = xn, fn, gn, gr
ok = bool((g <= 0).all())
log(f'rest1 done f={f:.12f} g={g} ok={ok}')
if ok:
    save(x, 'istep')
