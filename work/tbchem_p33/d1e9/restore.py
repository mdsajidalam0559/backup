"""Robust feasibility restoration from an AL iterate: damped Gauss-Newton min-norm steps, all 3 constraints as equalities
at slightly-inside targets. Usage: restore.py state_in.npz state_out.npz"""
import sys, numpy as np
import opt
from opt import fg_all, save, log

TGT = np.array([-2e-8, -2e-8, -2e-10])


def restore(x, iters=40):
    f, g, grads = fg_all(x)
    for it in range(iters):
        r = g - TGT
        log(f'  restore it {it}: f={f:.12f} g={g}')
        if (g <= 0).all() and (g >= 4 * TGT).all():
            return x, f, g, True
        J = np.stack(grads[1:])
        free = x > 1e-14
        Jf = J * free
        d = -Jf.T @ np.linalg.solve(Jf @ Jf.T, r)
        a = 1.0
        while a > 1e-4:
            xn = np.maximum(x + a * d, 0.0)
            fn, gn, gr = fg_all(xn)
            if np.max(np.abs(gn - TGT)) < np.max(np.abs(r)):
                break
            a *= 0.5
        x, f, g, grads = xn, fn, gn, gr
    return x, f, g, bool((g <= 0).all())


if __name__ == '__main__':
    x = np.load(sys.argv[1])['x']
    x, f, g, ok = restore(x)
    log(f'restore done: f={f:.12f} g={g} ok={ok}')
    if ok:
        tag = sys.argv[2]
        save(x, tag)
