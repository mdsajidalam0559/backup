"""Iterated careful step (projected descent + Gauss-Newton retraction) on lambda_eff at fixed angle words.

Each iteration: at the current feasible x, take the constraint-projected descent direction of lambda_eff (free set =
positive variables plus zero variables whose gradient points inward), add the correction that puts the three gates on
their targets, line-search the step length, retract with Gauss-Newton, and keep the best point that is feasible with
margins (e1, e2 <= -4e-10 relative, gap <= 0). Saves state_iter.npz after every accepted iteration.
usage: python iterstep.py NITER
"""
import sys, time
NITER = int(sys.argv[1]) if len(sys.argv) > 1 else 50
sys.argv = ['opt.py', '0']
import numpy as np
from opt import fg_all, restore, x0, save, log

tgt = np.array([-5e-10, -5e-10, -1.5e-11])


def ok(g):
    return bool((g <= 0).all() and g[0] <= -4e-10 and g[1] <= -4e-10)


x = x0.copy()
f, g, _ = fg_all(x)
if not ok(g):
    x, f, g = restore(x)
fstart = f
log(f'iter start f={f:.12f} g={g} feasible={ok(g)}')
alist = [10.0 ** e for e in range(-9, -3)]
for it in range(NITER):
    t = time.time()
    f0, g0, (gf, g1, g2, g3) = fg_all(x)
    free = (x > 0) | (gf < 0)
    J = np.stack([g1, g2, g3]) * free
    gff = gf * free
    y, *_ = np.linalg.lstsq(J.T, gff, rcond=None)
    pd = -(gff - J.T @ y)
    corr = J.T @ np.linalg.solve(J @ J.T, tgt - g0)
    best = None
    for a in alist:
        xc, fc, gc = restore(np.maximum(x + corr + a * pd, 0.0))
        if ok(gc) and fc < f0 and (best is None or fc < best[0]):
            best = (fc, xc, gc, a)
    if best is None:
        log(f'it {it}: no improvement at f={f0:.12f}; stop')
        break
    x = best[1]
    a0 = best[3]
    alist = sorted({a0 * s for s in (0.1, 0.3, 1.0, 3.0, 10.0)} | {1e-6, 1e-5})
    save(x, 'iter')
    log(f'it {it}: f={best[0]:.12f} gain {f0 - best[0]:.3e} total {fstart - best[0]:.3e} a={a0:.1e} '
        f'g={best[2]} nfree={int(free.sum())} {time.time() - t:.0f}s')
log(f'iter done: f {fstart:.12f} -> {fg_all(x)[0]:.12f}')
