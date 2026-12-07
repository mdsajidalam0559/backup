"""Augmented-Lagrangian L-BFGS-B refit of (w, w_B) at fixed angle words.

Variables (all >= 0): wp, wn (R,B,C) with w = wp - wn; bp, bn (R,C) with w_B = bp - bn; W = w_B - sum_b w.
Lambda is modelled with sum_b (wp+wn) + (bp+bn) (an upper bound, equal at complementarity).
"""
import sys, math, time, json, numpy as np, torch
from scipy.optimize import minimize
torch.set_num_threads(4)
from model import Model

G_FLOOR = 3.914898
DEL = float(sys.argv[1]) if len(sys.argv) > 1 else 3e-9
T1 = T2 = 0.02 - DEL
GIN = G_FLOOR + DEL
m = Model()
R, B, C = m.R, m.B, m.C
nw = R * B * C; nb = R * C
w0 = m.w0; wB0 = m.W0 + w0.sum(1)
x0 = np.concatenate([np.maximum(w0, 0).ravel(), np.maximum(-w0, 0).ravel(), np.maximum(wB0, 0).ravel(), np.maximum(-wB0, 0).ravel()])


def unpack(xt):
    wp = xt[:nw].reshape(R, B, C); wn = xt[nw:2 * nw].reshape(R, B, C)
    bp = xt[2 * nw:2 * nw + nb].reshape(R, C); bn = xt[2 * nw + nb:].reshape(R, C)
    w = wp - wn; wB = bp - bn; W = wB - w.sum(1)
    return w, W, wp + wn, bp + bn


def evalx(xt):
    w, W, wabs, babs = unpack(xt)
    r = m.metrics_t(w, W, wabs=wabs)
    # Lambda with modelled |w_B| (babs)
    Lam = r['ev'].abs().sum() + 0.25 * ((wabs.sum(1) + babs) ** 2).sum()
    gap = r['gap']
    f = torch.sqrt(gap * (2 * Lam - gap))
    g = torch.stack([r['e1sq'] / T1 ** 2 - 1, r['e2sq'] / T2 ** 2 - 1, (GIN - gap)])
    return f, g, r


def fg_all(x):
    """f, g and their gradients (numpy)."""
    xt = torch.tensor(x, requires_grad=True)
    f, g, _ = evalx(xt)
    grads = []
    for k in range(4):
        out = f if k == 0 else g[k - 1]
        gr, = torch.autograd.grad(out, xt, retain_graph=k < 3)
        grads.append(gr.numpy().copy())
    return f.item(), g.detach().numpy(), grads


def kkt_estimate(x):
    f, g, (gf, g1, g2, g3) = fg_all(x)
    free = x > 0
    J = np.stack([g1, g2, g3])[:, free]; gf = gf[free]
    y, *_ = np.linalg.lstsq(J.T, -gf, rcond=None)
    res = gf + J.T @ y
    return f, g, y, np.linalg.norm(gf), np.linalg.norm(res)


def restore(x, target=None, iters=6):
    """Gauss-Newton min-norm steps putting violated constraints to their targets (free vars only)."""
    for it in range(iters):
        f, g, (gf, g1, g2, g3) = fg_all(x)
        tgt_all = np.array([-5e-10, -5e-10, -1.5e-11])
        viol = np.ones(3, bool)
        if it > 0 and (g <= 0).all() and (g >= 3 * tgt_all).all():
            return x, f, g
        J = np.stack([g1, g2, g3])[viol]
        free = x > 0
        Jf = J * free
        tgt = tgt_all[viol]          # slightly inside
        d = -Jf.T @ np.linalg.solve(Jf @ Jf.T, g[viol] - tgt)
        x = np.maximum(x + d, 0.0)
    f, g, _ = fg_all(x)
    return x, f, g


def log(s):
    print(s, flush=True)
    with open('opt_log.txt', 'a') as fh:
        fh.write(s + '\n')


def save(x, tag):
    xt = torch.tensor(x)
    w, W, _, _ = unpack(xt)
    w = w.numpy(); wB = (W + w.sum(1)) if False else None
    bp = x[2 * nw:2 * nw + nb].reshape(R, C); bn = x[2 * nw + nb:].reshape(R, C)
    np.savez(f'state_{tag}.npz', w=w, H2_I=bp - bn, x=x)


if __name__ == '__main__':
    f0, g0, y0, ngf, nres = kkt_estimate(x0)
    log(f'start f={f0:.12f} g={g0} KKT y={y0} |grad f|={ngf:.3e} |KKT res|={nres:.3e}')
    y = np.maximum(y0, 0.0)
    mu = np.array([1e4, 1e4, 1e4])
    x = x0.copy()
    import os
    if os.path.exists('al_state.npz'):
        st = np.load('al_state.npz'); x = st['x']; y = st['y']; mu = st['mu']
        log(f'warm start y={y} mu={mu}')
    best = None
    ncall = [0]
    for outer in range(int(sys.argv[2]) if len(sys.argv) > 2 else 12):
        def fun(xv):
            xt = torch.tensor(xv, requires_grad=True)
            f, g, _ = evalx(xt)
            yt = torch.tensor(y); mut = torch.tensor(mu)
            L = f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
            if not torch.isfinite(L):
                return 1e10, np.zeros_like(xv)
            L.backward()
            ncall[0] += 1
            return L.item(), xt.grad.numpy().copy()
        t = time.time()
        res = minimize(fun, x, jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(x),
                       options=dict(maxiter=400, maxcor=30, ftol=1e-16, gtol=1e-12, maxfun=600))
        x = res.x
        f, g, _ = fg_all(x)
        ynew = np.maximum(0, y + mu * g)
        log(f'outer {outer}: f={f:.12f} g={g} y={y} mu={mu} nit={res.nit} {res.message} {time.time()-t:.0f}s')
        for i in range(3):
            if g[i] > 0 and best is not None and g[i] > 0.25 * best[i]:
                mu[i] *= 10
        best = np.maximum(g, 0)
        y = ynew
        save(x, 'al')
        np.savez('al_state.npz', x=x, y=y, mu=mu)
        xr, fr, gr = restore(x.copy())
        log(f'   restored: f={fr:.12f} g={gr} feasible={bool((gr <= 0).all())}')
        if (gr <= 0).all():
            save(xr, 'feas')
