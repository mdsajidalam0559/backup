"""Weight-table optimisation library (Gram-form model), device-agnostic."""
import os, sys, time, math, json, numpy as np, torch
from scipy.optimize import minimize
torch.set_default_dtype(torch.float64)
G_FLOOR = 3.914898
Y0 = np.array([0.18156615, 5.85853724, 5.48313283])


class Fast:
    def __init__(self, cache, dev='cpu'):
        z = np.load(cache)
        self.dev = dev
        self.w0 = z['w0']; self.W0 = z['W0']
        self.R, self.B, self.C = self.w0.shape
        t = lambda a: torch.tensor(a, device=dev)
        R, B = self.R, self.B
        self.U = t(z['U']).reshape(R, B, -1)
        self.Kc = t(z['K'].reshape(R * B, R, B).transpose(1, 0, 2).copy())
        self.Nr = t(z['Nr']); self.M2 = float(z['M2'])
        self.H0 = t(z['H0']); self.V1 = t(z['V1']); self.pair = torch.as_tensor(z['pair'], device=dev)
        self.ecore, self.eta, self.beta, self.Eu = [float(v) for v in z['consts']]
        self.nw = R * B * self.C; self.nb = R * self.C

    def e2sq(self, w):
        R, B, C = w.shape
        KW = torch.bmm(self.Kc, w).permute(1, 0, 2).reshape(R, B, R * C)
        Y = torch.bmm(w.transpose(1, 2), KW)
        return (Y * Y).sum() - 2 * (torch.bmm(self.Nr, w) * w).sum() + self.M2

    def parts(self, w, W, wabs=None, babs=None, lam2=None):
        if wabs is None: wabs = w.abs()
        a = torch.bmm(w, W.unsqueeze(2)).reshape(-1)
        Uf = self.U.reshape(a.shape[0], -1)
        h = self.H0 - (Uf.T * a) @ Uf
        h = 0.5 * (h + h.T)
        ev, phi = torch.linalg.eigh(h)
        Q = (self.V1.T * ev[self.pair]) @ self.V1
        e1sq = ((Q - h) ** 2).sum()
        e2sq = self.e2sq(w)
        if babs is None: babs = (W + w.sum(1)).abs()
        if lam2 is None: lam2 = 0.25 * ((wabs.sum(1) + babs) ** 2).sum()
        Lam = ev.abs().sum() + lam2
        gap = self.Eu - (self.ecore - self.eta * self.beta - (ev.abs().sum() - ev.sum()) - 0.5 * (W ** 2).sum())
        leff = torch.sqrt(gap * (2 * Lam - gap))
        return dict(e1sq=e1sq, e2sq=e2sq, Lam=Lam, gap=gap, leff=leff, ev=ev)

    # ---- split-variable interface
    def pack(self, w, wB):
        return np.concatenate([np.maximum(w, 0).ravel(), np.maximum(-w, 0).ravel(), np.maximum(wB, 0).ravel(), np.maximum(-wB, 0).ravel()])

    def unpack_np(self, x):
        nw, nb = self.nw, self.nb
        return (x[:nw] - x[nw:2 * nw]).reshape(self.R, self.B, self.C), (x[2 * nw:2 * nw + nb] - x[2 * nw + nb:]).reshape(self.R, self.C)

    def evalx(self, xt, T1=0.02, T2=0.02, GIN=G_FLOOR):
        R, B, C, nw, nb = self.R, self.B, self.C, self.nw, self.nb
        wp = xt[:nw].reshape(R, B, C); wn = xt[nw:2 * nw].reshape(R, B, C)
        bp = xt[2 * nw:2 * nw + nb].reshape(R, C); bn = xt[2 * nw + nb:].reshape(R, C)
        w = wp - wn; W = (bp - bn) - w.sum(1)
        r = self.parts(w, W, wabs=wp + wn, babs=bp + bn)
        g = torch.stack([r['e1sq'] / T1 ** 2 - 1, r['e2sq'] / T2 ** 2 - 1, GIN - r['gap']])
        return r['leff'], g

    def fg(self, x, **kw):
        with torch.no_grad():
            f, g = self.evalx(torch.tensor(x, device=self.dev), **kw)
        return f.item(), g.cpu().numpy()

    def true_metrics(self, w, wB):
        with torch.no_grad():
            wt = torch.tensor(w, device=self.dev); Wt = torch.tensor(wB, device=self.dev) - wt.sum(1)
            r = self.parts(wt, Wt)
        return dict(e1=math.sqrt(r['e1sq'].item()), e2=math.sqrt(max(r['e2sq'].item(), 0)), Lam=r['Lam'].item(), gap=r['gap'].item(), leff=r['leff'].item())


def e2min(FM, w, iters=20000, seconds=300, log=print, tag=''):
    R, B, C = FM.R, FM.B, FM.C
    def fun(xv):
        wt = torch.tensor(xv.reshape(R, B, C), device=FM.dev, requires_grad=True)
        v = FM.e2sq(wt); g, = torch.autograd.grad(v, wt)
        return v.item() * 1e4, g.cpu().numpy().ravel() * 1e4
    x = w.ravel().copy(); t = time.time(); done = 0; last = None
    while done < iters and time.time() - t < seconds:
        res = minimize(fun, x, jac=True, method='L-BFGS-B', options=dict(maxiter=1000, maxcor=40, ftol=0, gtol=0, maxfun=10 ** 6))
        x = res.x; done += res.nit
        e = math.sqrt(max(res.fun, 0) / 1e4) * 1e3
        log(f'{tag} it {done} e2 = {e:.6f} mHa {time.time() - t:.0f}s')
        if res.nit < 5 or (last is not None and last - e < 1e-7): break
        last = e
    return x.reshape(R, B, C), e


def refit(FM, x, y=None, mu=None, T1=0.02, T2=0.02, GIN=G_FLOOR, outer=6, iters=300, log=print, mu_max=1e9, seconds=1e9):
    y = Y0.copy() if y is None else np.array(y, float)
    mu = np.full(3, 1e4) if mu is None else np.array(mu, float)
    prev = None; t0 = time.time()
    for o in range(outer):
        if time.time() - t0 > seconds: break
        yt = torch.tensor(y, device=FM.dev); mut = torch.tensor(mu, device=FM.dev)
        def fun(xv):
            xt = torch.tensor(xv, device=FM.dev, requires_grad=True)
            f, g = FM.evalx(xt, T1, T2, GIN)
            L = f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
            if not torch.isfinite(L):
                return 1e10, np.zeros_like(xv)
            gr, = torch.autograd.grad(L, xt)
            return L.item(), gr.cpu().numpy()
        t = time.time()
        res = minimize(fun, x, jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(x),
                       options=dict(maxiter=iters, maxcor=30, ftol=1e-17, gtol=1e-13, maxfun=int(iters * 1.3)))
        x = res.x
        f, g = FM.fg(x, T1=T1, T2=T2, GIN=GIN)
        log(f'  outer {o}: f={f:.10f} est={f + float(y @ g):.10f} g={np.array2string(g, precision=3)} y={np.array2string(y, precision=4)} mu={mu} nit={res.nit} {time.time() - t:.0f}s')
        gp = np.maximum(g, 0)
        for i in range(3):
            if prev is not None and gp[i] > 0.25 * prev[i] and gp[i] > 1e-11 and mu[i] < mu_max:
                mu[i] *= 10
        prev = gp
        y = np.maximum(0, y + mu * g)
    return x, y, mu


def lb_relax(FM, w, wB, eps=1e-7, outer=10, iters=2000, log=print, seconds=1e9):
    """Gauge-free relaxation: Lam2 -> .25 sum_ij (sqrt(G~_ij^2+eps^2)-eps)."""
    R, B, C, nw = FM.R, FM.B, FM.C, FM.nw
    def ev(xt):
        w = xt[:nw].reshape(R, B, C); wB = xt[nw:].reshape(R, C); W = wB - w.sum(1)
        Mx = torch.cat([w, wB[:, None, :]], 1)
        G = torch.bmm(Mx, Mx.transpose(1, 2))
        lam2 = 0.25 * (torch.sqrt(G * G + eps ** 2) - eps).sum()
        r = FM.parts(w, W, lam2=lam2)
        g = torch.stack([r['e1sq'] / 4e-4 - 1, r['e2sq'] / 4e-4 - 1, G_FLOOR - r['gap']])
        return r['leff'], g
    x = np.concatenate([w.ravel(), wB.ravel()])
    y = Y0.copy(); mu = np.full(3, 1e4); t0 = time.time()
    with torch.no_grad(): f, g = ev(torch.tensor(x, device=FM.dev))
    log(f'LB start relaxed f={f.item():.8f} g={g.cpu().numpy()}')
    for o in range(outer):
        if time.time() - t0 > seconds: break
        yt, mut = torch.tensor(y, device=FM.dev), torch.tensor(mu, device=FM.dev)
        def fun(xv):
            xt = torch.tensor(xv, device=FM.dev, requires_grad=True)
            f, g = ev(xt)
            L = f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
            gr, = torch.autograd.grad(L, xt); return L.item(), gr.cpu().numpy()
        t = time.time()
        res = minimize(fun, x, jac=True, method='L-BFGS-B', options=dict(maxiter=iters, maxcor=30, ftol=1e-16, gtol=1e-11, maxfun=int(iters * 1.3)))
        x = res.x
        with torch.no_grad(): f, g = ev(torch.tensor(x, device=FM.dev))
        g = g.cpu().numpy()
        tm = FM.true_metrics(x[:nw].reshape(R, B, C), x[nw:].reshape(R, C))
        log(f'LB outer {o}: relaxed f={f.item():.8f} est-feas {f.item() + y @ g:.8f} true-leff-this-gauge={tm["leff"]:.6f} g={np.array2string(g, precision=3)} y={np.array2string(y, precision=4)} nit={res.nit} {time.time() - t:.0f}s')
        y = np.maximum(0, y + mu * g)
    return x[:nw].reshape(R, B, C), x[nw:].reshape(R, C), y
