"""AL (fixed or updated multipliers) + preconditioned projected Newton-CG; split variables; recentred model.
alp.py TAG init OUTER NEWTON CGMAX SECONDS   (env: PREC=full|none, RIDGE, CGTOL)"""
import sys, os, time, math, numpy as np, torch
from fast2 import Fast2, G_FLOOR
from fast import CACHE
from pncg import pncg
torch.set_num_threads(int(os.environ.get('NT', '4')))
E2REF = 0.0003999999997999995
FM = Fast2(e2ref_sq=E2REF)
R, B, C = FM.R, FM.B, FM.C; nw = R * B * C; nb = R * C
Y0 = np.array([0.18156615, 5.85853724, 5.48313283])
Kfull = torch.tensor(np.load(CACHE)['K'])
RIDGE = float(os.environ.get('RIDGE', '1e-4'))
Kinv = torch.linalg.inv(Kfull + RIDGE * torch.eye(R * B))
PREC = os.environ.get('PREC', 'full')
state = {}


def pack(w, wB):
    return np.concatenate([np.maximum(w, 0).ravel(), np.maximum(-w, 0).ravel(), np.maximum(wB, 0).ravel(), np.maximum(-wB, 0).ravel()])


def unpack_np(x):
    return (x[:nw] - x[nw:2 * nw]).reshape(R, B, C), (x[2 * nw:2 * nw + nb] - x[2 * nw + nb:]).reshape(R, C)


def repack(xt):
    """enforce complementarity wp*wn=0, bp*bn=0 (never increases the modelled objective)."""
    w = xt[:nw] - xt[nw:2 * nw]; b = xt[2 * nw:2 * nw + nb] - xt[2 * nw + nb:]
    return torch.cat([w.clamp(min=0), (-w).clamp(min=0), b.clamp(min=0), (-b).clamp(min=0)])


def evalx(xt, T1=0.02, T2=0.02, GIN=G_FLOOR):
    wp = xt[:nw].reshape(R, B, C); wn = xt[nw:2 * nw].reshape(R, B, C)
    bp = xt[2 * nw:2 * nw + nb].reshape(R, C); bn = xt[2 * nw + nb:].reshape(R, C)
    w = wp - wn; W = (bp - bn) - w.sum(1)
    r = FM.parts(w, W, wabs=wp + wn, babs=bp + bn)
    g = torch.stack([r['e1sq'] / T1 ** 2 - 1, r['e2sq'] / T2 ** 2 - 1, GIN - r['gap']])
    return r['leff'], g


def prep(x, free):
    w = (x[:nw] - x[nw:2 * nw]).reshape(R, B, C)
    Wb = torch.zeros(R * B, R * C)
    for r in range(R): Wb[r * B:(r + 1) * B, r * C:(r + 1) * C] = w[r]
    S = Wb.T @ Kfull @ Wb
    S = S + 1e-3 * S.diagonal().mean() * torch.eye(R * C)
    state['Sinv'] = torch.linalg.inv(S)
    state['scale'] = 1.0 / (4 * state['y2'] / 4e-4)


def precond(v, free):
    if PREC == 'none': return v * free
    fp = free[:nw]; fn = free[nw:2 * nw]
    vw = (v[:nw] * fp - v[nw:2 * nw] * fn).reshape(R, B, C)
    big = torch.zeros(R * B, R * C)
    for r in range(R): big[r * B:(r + 1) * B, r * C:(r + 1) * C] = vw[r]
    Z = Kinv @ big @ state['Sinv']
    zw = torch.stack([Z[r * B:(r + 1) * B, r * C:(r + 1) * C] for r in range(R)]).reshape(-1) * state['scale']
    out = torch.empty_like(v)
    out[:nw] = zw * fp; out[nw:2 * nw] = -zw * fn
    out[2 * nw:] = v[2 * nw:] * free[2 * nw:] * state.get('bscale', 10.0)
    return out


def run(x, tag, outer, nnewton, cgmax, seconds, y=None, mu=None, log=print, T=(0.02, 0.02, G_FLOOR), update=True):
    y = Y0.copy() if y is None else np.array(y, float); mu = np.full(3, 1e4) if mu is None else np.array(mu, float)
    xt = torch.tensor(x); t0 = time.time(); prev = None
    for o in range(outer):
        yt, mut = torch.tensor(y), torch.tensor(mu); state['y2'] = max(y[1], 1.0)
        def fun(v):
            f, g = evalx(v, *T)
            return f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
        def rep(v):
            with torch.no_grad(): f, g = evalx(v, *T)
            return f'f={f.item():.9f} est={f.item() + float(y @ g.numpy()):.9f} g={np.array2string(g.numpy(), precision=2)}'
        xt = pncg(fun, xt, precond=precond, prep=prep, iters=nnewton, cg_max=cgmax, cg_tol=float(os.environ.get('CGTOL', '0.05')), log=log, tag=f'{tag} o{o}', report=rep,
                  seconds=max(10, seconds - (time.time() - t0)), repack=repack)
        with torch.no_grad(): f, g = evalx(xt, *T)
        g = g.numpy(); gp = np.maximum(g, 0)
        if update:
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
    else:
        w = FM.w0; wB = FM.W0 + FM.w0.sum(1)
    if os.environ.get('NOISE'):
        s = float(os.environ['NOISE']); rng = np.random.default_rng(int(os.environ.get('SEED', '1')))
        w = w * (1 + s * rng.standard_normal(w.shape)); wB = wB * (1 + s * rng.standard_normal(wB.shape))
    run(pack(w, wB), tag, int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]), y=y, mu=mu, log=log)
