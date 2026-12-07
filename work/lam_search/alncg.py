"""AL + projected Newton-CG on split variables, recentred high-precision model.
alncg.py TAG init(-|state.npz) OUTER NEWTON_PER_OUTER CGMAX SECONDS"""
import sys, os, time, math, numpy as np, torch
from fast2 import Fast2, G_FLOOR
from ncg import newton_cg
torch.set_num_threads(int(os.environ.get('NT', '4')))
E2REF = 0.0003999999997999995      # exact-model e2^2 at v10 point
FM = Fast2(e2ref_sq=E2REF)
R, B, C = FM.R, FM.B, FM.C; nw = R * B * C; nb = R * C
Y0 = np.array([0.18156615, 5.85853724, 5.48313283])


def pack(w, wB):
    return np.concatenate([np.maximum(w, 0).ravel(), np.maximum(-w, 0).ravel(), np.maximum(wB, 0).ravel(), np.maximum(-wB, 0).ravel()])


def unpack_np(x):
    return (x[:nw] - x[nw:2 * nw]).reshape(R, B, C), (x[2 * nw:2 * nw + nb] - x[2 * nw + nb:]).reshape(R, C)


def evalx(xt, T1=0.02, T2=0.02, GIN=G_FLOOR):
    wp = xt[:nw].reshape(R, B, C); wn = xt[nw:2 * nw].reshape(R, B, C)
    bp = xt[2 * nw:2 * nw + nb].reshape(R, C); bn = xt[2 * nw + nb:].reshape(R, C)
    w = wp - wn; W = (bp - bn) - w.sum(1)
    r = FM.parts(w, W, wabs=wp + wn, babs=bp + bn)
    g = torch.stack([r['e1sq'] / T1 ** 2 - 1, r['e2sq'] / T2 ** 2 - 1, GIN - r['gap']])
    return r['leff'], g


def run(x, tag, outer, nnewton, cgmax, seconds, y=None, mu=None, log=print, T=(0.02, 0.02, G_FLOOR)):
    y = Y0.copy() if y is None else y; mu = np.full(3, 1e4) if mu is None else mu
    xt = torch.tensor(x); t0 = time.time(); prev = None
    for o in range(outer):
        yt, mut = torch.tensor(y), torch.tensor(mu)
        def fun(v):
            f, g = evalx(v, *T)
            return f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
        def rep(v):
            with torch.no_grad(): f, g = evalx(v, *T)
            return f'f={f.item():.10f} est={f.item() + float(y @ g.numpy()):.10f} g={np.array2string(g.numpy(), precision=2)}'
        xt = newton_cg(fun, xt, lower=0.0, iters=nnewton, cg_max=cgmax, log=log, tag=f'{tag} o{o}', report=rep, seconds=max(10, seconds - (time.time() - t0)))
        with torch.no_grad(): f, g = evalx(xt, *T)
        g = g.numpy(); gp = np.maximum(g, 0)
        for i in range(3):
            if prev is not None and gp[i] > 0.25 * prev[i] and gp[i] > 1e-11 and mu[i] < 1e9: mu[i] *= 10
        prev = gp
        y = np.maximum(0, y + mu * g)
        w, wB = unpack_np(xt.numpy()); np.savez(f'runs/{tag}_state.npz', w=w, H2_I=wB, y=y, mu=mu)
        log(f'{tag} OUTER {o}: f={f.item():.10f} g={g} new y={y} mu={mu} {time.time() - t0:.0f}s')
        if time.time() - t0 > seconds: break
    return xt.numpy(), y, mu


if __name__ == '__main__':
    tag = sys.argv[1]; os.makedirs('runs', exist_ok=True)
    lf = open(f'runs/{tag}.log', 'a')
    def log(s):
        print(s, flush=True); lf.write(s + '\n'); lf.flush()
    y = mu = None
    if sys.argv[2] != '-':
        st = np.load(sys.argv[2]); w = st['w']; wB = st['H2_I']
        if 'y' in st.files and os.environ.get('WARM', '1') == '1': y = st['y']; mu = st['mu'] if 'mu' in st.files else None
    else:
        w = FM.w0; wB = FM.W0 + FM.w0.sum(1)
    run(pack(w, wB), tag, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), y=y, mu=mu, log=log)
