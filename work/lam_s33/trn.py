"""Trust-region (Steihaug) Newton-CG on the AL in split variables with bound clamp. Local polish along soft directions.
trn.py TAG init ITERS CGMAX SECONDS [delta0]"""
import os, sys, time, math, numpy as np, torch
import alp
from alp import FM, pack, unpack_np, repack, evalx, Y0, nw, nb, R, B, C


def steihaug(hvp, b, delta, kmax, tol):
    d = torch.zeros_like(b); r = b.clone(); p = r.clone(); rr = (r * r).sum(); r0 = rr.sqrt().item(); k = 0
    def to_boundary(d, p):
        a = (p * p).sum(); bq = 2 * (d * p).sum(); c = (d * d).sum() - delta ** 2
        return (-bq + torch.sqrt(bq * bq - 4 * a * c)) / (2 * a)
    for k in range(1, kmax + 1):
        Hp = hvp(p); pHp = (p * Hp).sum()
        if pHp <= 0:
            return d + to_boundary(d, p) * p, k, 'negc'
        a = rr / pHp; dn = d + a * p
        if dn.norm() >= delta:
            return d + to_boundary(d, p) * p, k, 'bnd'
        d = dn; r = r - a * Hp; rr2 = (r * r).sum()
        if rr2.sqrt().item() < tol * r0: return d, k, 'tol'
        p = r + (rr2 / rr) * p; rr = rr2
    return d, k, 'max'


def trn(x, y, mu, iters, cgmax, seconds, delta=1e-4, log=print, tag='', T=(0.02, 0.02, alp.G_FLOOR), cgtol=1e-3):
    yt, mut = torch.tensor(y), torch.tensor(mu); t0 = time.time()
    def fun(v):
        f, g = evalx(v, *T)
        return f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
    x = repack(x)
    for it in range(iters):
        xr = x.clone().requires_grad_(True); L = fun(xr)
        g, = torch.autograd.grad(L, xr, create_graph=True); gd = g.detach()
        free = ~((x <= 0) & (gd >= 0))
        b = -gd * free
        def hvp(v):
            hv, = torch.autograd.grad(g, xr, grad_outputs=v, retain_graph=True); return hv * free
        d, k, why = steihaug(hvp, b, delta, cgmax, cgtol)
        Hd = hvp(d); model = (-(b * d).sum() + 0.5 * (d * Hd).sum()).item()
        with torch.no_grad():
            xn = torch.clamp(x + d, min=0); Ln = fun(xn).item()
            nclamp = int(((x + d) < 0).sum())
        actual = Ln - L.item(); rho = actual / model if model < 0 else -1
        acc = rho > 0.05 and actual < 0
        if acc: x = repack(xn)
        if rho < 0.25: delta *= 0.3
        elif rho > 0.75 and why in ('bnd', 'negc'): delta *= 2.5
        with torch.no_grad(): f, gg = evalx(x, *T)
        est = f.item() + float(y @ gg.numpy())
        log(f'{tag} it {it}: L={min(Ln, L.item()):.12f} model={model:.2e} actual={actual:.2e} rho={rho:.2f} cg={k}/{why} delta={delta:.1e} |pg|={b.norm().item():.1e} nfree={int(free.sum())} nclamp={nclamp} est={est:.10f} g={np.array2string(gg.numpy(), precision=2)} {time.time() - t0:.0f}s')
        if time.time() - t0 > seconds or delta < 1e-12: break
    with torch.no_grad(): f, gg = evalx(x, *T)
    return x, f.item(), gg.numpy()


if __name__ == '__main__':
    tag = sys.argv[1]; os.makedirs('runs', exist_ok=True)
    lf = open(f'runs/{tag}.log', 'a')
    def log(s):
        print(s, flush=True); lf.write(s + '\n'); lf.flush()
    y = Y0.copy(); mu = np.full(3, float(os.environ.get('MU', '1e4')))
    if sys.argv[2] != '-':
        st = np.load(sys.argv[2]); w = st['w']; wB = st['H2_I']
        if 'y' in st.files: y = st['y']
    else:
        w = FM.w0; wB = FM.W0 + FM.w0.sum(1)
    x = torch.tensor(pack(w, wB)); t0 = time.time(); SEC = float(sys.argv[5]); delta = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-4
    for o in range(int(os.environ.get('OUTER', '1'))):
        x, f, g = trn(x, y, mu, int(sys.argv[3]), int(sys.argv[4]), SEC / int(os.environ.get('OUTER', '1')), delta=delta, log=log, tag=f'{tag} o{o}')
        y = np.maximum(0, y + mu * g)
        w, wB = unpack_np(x.numpy()); np.savez(f'runs/{tag}_state.npz', w=w, H2_I=wB, y=y, mu=mu)
        log(f'{tag} OUTER {o}: f={f:.10f} g={g} y={y}')
