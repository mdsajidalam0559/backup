"""Fast AL refit (split vars, L-BFGS-B) on the Gram-form model. Library + CLI.
CLI: al.py TAG [init_state.npz] [outer] [iters]   -> runs/TAG_state.npz, runs/TAG.log"""
import sys, os, time, math, numpy as np, torch
from scipy.optimize import minimize
from fast import Fast, G_FLOOR
torch.set_num_threads(int(os.environ.get('NT', '3')))
FM = Fast()
R, B, C = FM.R, FM.B, FM.C
nw = R * B * C; nb = R * C
Y_KKT = np.array([0.18156615, 5.85853724, 5.48313283])


def pack(w, wB):
    return np.concatenate([np.maximum(w, 0).ravel(), np.maximum(-w, 0).ravel(), np.maximum(wB, 0).ravel(), np.maximum(-wB, 0).ravel()])


def unpack_np(x):
    w = (x[:nw] - x[nw:2 * nw]).reshape(R, B, C)
    wB = (x[2 * nw:2 * nw + nb] - x[2 * nw + nb:]).reshape(R, C)
    return w, wB


def evalx(xt, T1, T2, GIN):
    wp = xt[:nw].reshape(R, B, C); wn = xt[nw:2 * nw].reshape(R, B, C)
    bp = xt[2 * nw:2 * nw + nb].reshape(R, C); bn = xt[2 * nw + nb:].reshape(R, C)
    w = wp - wn; W = (bp - bn) - w.sum(1)
    r = FM.parts(w, W, wabs=wp + wn, babs=bp + bn)
    g = torch.stack([r['e1sq'] / T1 ** 2 - 1, r['e2sq'] / T2 ** 2 - 1, GIN - r['gap']])
    return r['leff'], g


def fg(x, T1=0.02, T2=0.02, GIN=G_FLOOR):
    with torch.no_grad():
        f, g = evalx(torch.tensor(x), T1, T2, GIN)
    return f.item(), g.numpy()


def refit(x, y=None, mu=None, T1=0.02, T2=0.02, GIN=G_FLOOR, outer=6, iters=300, log=print, mu_max=1e9):
    y = Y_KKT.copy() if y is None else np.array(y, float)
    mu = np.full(3, 1e4) if mu is None else np.array(mu, float)
    prev = None
    for o in range(outer):
        yt = torch.tensor(y); mut = torch.tensor(mu)
        def fun(xv):
            xt = torch.tensor(xv, requires_grad=True)
            f, g = evalx(xt, T1, T2, GIN)
            L = f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
            if not torch.isfinite(L):
                return 1e10, np.zeros_like(xv)
            gr, = torch.autograd.grad(L, xt)
            return L.item(), gr.numpy()
        t = time.time()
        res = minimize(fun, x, jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(x),
                       options=dict(maxiter=iters, maxcor=30, ftol=1e-17, gtol=1e-13, maxfun=int(iters * 1.3)))
        x = res.x
        f, g = fg(x, T1, T2, GIN)
        log(f'  outer {o}: f={f:.10f} g={np.array2string(g, precision=3)} y={np.array2string(y, precision=4)} mu={mu} nit={res.nit} {time.time() - t:.0f}s')
        gp = np.maximum(g, 0)
        for i in range(3):
            if prev is not None and gp[i] > 0.25 * prev[i] and gp[i] > 1e-11 and mu[i] < mu_max:
                mu[i] *= 10
        prev = gp
        y = np.maximum(0, y + mu * g)
    return x, y, mu


def lin_feas_f(x, y, T1=0.02, T2=0.02, GIN=G_FLOOR):
    """first-order estimate of lambda at exact feasibility: f + y.g"""
    f, g = fg(x, T1, T2, GIN)
    return f + float(y @ g), f, g


if __name__ == '__main__':
    tag = sys.argv[1]
    os.makedirs('runs', exist_ok=True)
    lf = open(f'runs/{tag}.log', 'a')
    def log(s):
        print(s, flush=True); lf.write(s + '\n'); lf.flush()
    if len(sys.argv) > 2 and sys.argv[2] != '-':
        st = np.load(sys.argv[2]); w = st['w']; wB = st['H2_I']
    else:
        w = FM.w0; wB = FM.W0 + FM.w0.sum(1)
    x = pack(w, wB)
    outer = int(sys.argv[3]) if len(sys.argv) > 3 else 6
    iters = int(sys.argv[4]) if len(sys.argv) > 4 else 300
    f, g = fg(x); log(f'start f={f:.10f} g={g}')
    y = mu = None
    for rep in range(outer):
        x, y, mu = refit(x, y, mu, outer=1, iters=iters, log=log)
        est, f, g = lin_feas_f(x, y)
        log(f' rep {rep}: est feasible lambda {est:.10f}')
        w, wB = unpack_np(x); np.savez(f'runs/{tag}_state.npz', w=w, H2_I=wB, y=y, mu=mu)
