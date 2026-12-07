"""Grow-then-prune basin move at fixed words: add 1 column/group (C=47), optimise the fixed-multiplier AL (Phi), prune the cheapest column, re-optimise at C=46.
gp.py TAG SEED ITERS47 ITERS46 [scale]"""
import sys, os, time, math, numpy as np, torch
from scipy.optimize import minimize
from fast import Fast, G_FLOOR
torch.set_num_threads(int(os.environ.get('NT', '4')))
FM = Fast(); R, B = FM.R, FM.B
Y = np.array([0.18156615, 5.85853724, 5.48313283]); MU = np.full(3, 1e4)
tag = sys.argv[1]; seed = int(sys.argv[2]); IT47 = int(sys.argv[3]); IT46 = int(sys.argv[4]); scale = float(sys.argv[5]) if len(sys.argv) > 5 else 0.02
lf = open(f'runs/{tag}.log', 'a')
def log(s):
    print(s, flush=True); lf.write(s + '\n'); lf.flush()

def mk(C):
    nw = R * B * C; nb = R * C
    def split(xt):
        wp = xt[:nw].reshape(R, B, C); wn = xt[nw:2 * nw].reshape(R, B, C)
        bp = xt[2 * nw:2 * nw + nb].reshape(R, C); bn = xt[2 * nw + nb:].reshape(R, C)
        return wp, wn, bp, bn
    def ev(xt):
        wp, wn, bp, bn = split(xt)
        w = wp - wn; W = (bp - bn) - w.sum(1)
        r = FM.parts(w, W, wabs=wp + wn, babs=bp + bn)
        g = torch.stack([r['e1sq'] / 4e-4 - 1, r['e2sq'] / 4e-4 - 1, G_FLOOR - r['gap']])
        return r['leff'], g
    yt, mut = torch.tensor(Y), torch.tensor(MU)
    def phi(xt):
        f, g = ev(xt)
        return f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
    def fun(xv):
        xt = torch.tensor(xv, requires_grad=True); L = phi(xt)
        gr, = torch.autograd.grad(L, xt); return L.item(), gr.numpy()
    def pack(w, wB):
        return np.concatenate([np.maximum(w, 0).ravel(), np.maximum(-w, 0).ravel(), np.maximum(wB, 0).ravel(), np.maximum(-wB, 0).ravel()])
    def unpack(x):
        return (x[:nw] - x[nw:2 * nw]).reshape(R, B, C), (x[2 * nw:2 * nw + nb] - x[2 * nw + nb:]).reshape(R, C)
    def opt(x, iters, name):
        t = time.time(); done = 0
        while done < iters:
            res = minimize(fun, x, jac=True, method='L-BFGS-B', bounds=[(0, None)] * len(x), options=dict(maxiter=min(500, iters - done), maxcor=30, ftol=1e-17, gtol=1e-13, maxfun=10 ** 6))
            x = res.x; done += max(res.nit, 1)
            with torch.no_grad(): f, g = ev(torch.tensor(x))
            log(f'{name} it {done}: Phi={res.fun:.9f} f={f.item():.9f} g={np.array2string(g.numpy(), precision=2)} {time.time() - t:.0f}s')
            if res.nit < 3: break
        return x, res.fun
    return dict(ev=ev, phi=phi, pack=pack, unpack=unpack, opt=opt)

rng = np.random.default_rng(seed)
w0 = FM.w0; wB0 = FM.W0 + w0.sum(1); C0 = w0.shape[2]
m46 = mk(C0); m47 = mk(C0 + 1)
with torch.no_grad(): log(f'Phi0 = {m46["phi"](torch.tensor(m46["pack"](w0, wB0))).item():.10f}')
# sign convention of columns: make new column follow the majority sign pattern of its group (w>=0, wB<0 after column sign normalisation)
newc = scale * np.abs(rng.standard_normal((R, B, 1))) * (rng.random((R, B, 1)) < 0.5)
w47 = np.concatenate([w0, newc], 2); wB47 = np.concatenate([wB0, -scale * np.ones((R, 1))], 1)
x, p47 = m47['opt'](m47['pack'](w47, wB47), IT47, 'C47')
w47, wB47 = m47['unpack'](x)
np.savez(f'runs/{tag}_c47.npz', w=w47, H2_I=wB47)
# prune: cheapest column per group
keep = []
with torch.no_grad():
    base = m47['phi'](torch.tensor(x)).item()
    for r in range(R):
        d = []
        for c in range(C0 + 1):
            w_ = w47.copy(); wB_ = wB47.copy(); w_[r, :, c] = 0; wB_[r, c] = 0
            d.append(m47['phi'](torch.tensor(m47['pack'](w_, wB_))).item() - base)
        d = np.array(d); c = int(d.argmin()); keep.append([k for k in range(C0 + 1) if k != c])
        log(f'group {r}: drop col {c} dPhi={d[c]:.5f} (new col dPhi={d[C0]:.5f}; 2nd {np.sort(d)[1]:.5f}) col l1 {np.abs(w47[r, :, c]).sum():.3f}')
w46 = np.stack([w47[r][:, keep[r]] for r in range(R)]); wB46 = np.stack([wB47[r][keep[r]] for r in range(R)])
x, p46 = m46['opt'](m46['pack'](w46, wB46), IT46, 'C46')
w, wB = m46['unpack'](x); np.savez(f'runs/{tag}_c46.npz', w=w, H2_I=wB, y=Y, mu=MU)
log(f'FINAL {tag}: Phi46={p46:.10f}')
