"""Bound-constrained QP on the local AL quadratic model (More-Toraldo GPCG):  min_d q(d)=g.d+1/2 d.H.d,  x+d>=0.
q* = second-order estimate of what is left in the local basin (bounds respected, no fake |w| reduction).
gpcg.py TAG STATE NHVP [PREC=jac|none] ; every checkpoint evaluates the true AL at x+d and saves runs/TAG_qp.npz"""
import os, sys, time, math, numpy as np, torch
torch.set_num_threads(int(os.environ.get('NT', '4')))
from alp import FM, pack, unpack_np, evalx, Y0, nw, nb, R, B, C
tag = sys.argv[1]; st = np.load(sys.argv[2]); NH = int(sys.argv[3]); PREC = os.environ.get('PREC', 'jac')
lf = open(f'runs/{tag}.log', 'a')
def log(s):
    print(s, flush=True); lf.write(s + '\n'); lf.flush()
x = torch.tensor(pack(st['w'], st['H2_I'])); y = torch.tensor(st['y'] if 'y' in st.files else Y0)
mu = torch.tensor([float(os.environ.get('MU', '1e4'))] * 3)
def fun(v):
    f, g = evalx(v)
    return f + (0.5 * mu * torch.clamp(g + y / mu, min=0) ** 2 - y ** 2 / (2 * mu)).sum()
xr = x.clone().requires_grad_(True); L = fun(xr); G, = torch.autograd.grad(L, xr, create_graph=True); gd = G.detach(); L0 = L.item()
nh = [0]
def hvp(v):
    nh[0] += 1
    hv, = torch.autograd.grad(G, xr, grad_outputs=v, retain_graph=True); return hv.detach()
lo = -x
with torch.no_grad():
    f0, g0 = evalx(x); est0 = f0.item() + float(y @ g0)
log(f'{tag} start L0={L0:.12f} est0={est0:.12f} |g|={gd.norm():.3e} n={x.numel()} prec={PREC}')
if PREC == 'jac':
    dg = torch.zeros_like(x)
    for _ in range(8):
        s = torch.randint(0, 2, x.shape, dtype=torch.float64) * 2 - 1; dg += s * hvp(s)
    dg = (dg / 8).abs().clamp(min=1e-3 * (dg / 8).abs().median())
else:
    dg = torch.ones_like(x)
d = torch.zeros_like(x); Hd = torch.zeros_like(x)
def qv(d, Hd): return float((gd * d).sum() + 0.5 * (d * Hd).sum())
q = 0.0; t0 = time.time(); hist = []
def proj(v): return torch.maximum(v, lo)
def check(final=False):
    with torch.no_grad():
        xn = torch.clamp(x + d, min=0); Pn = fun(xn).item(); fn, gn = evalx(xn); estn = fn.item() + float(y @ gn)
    log(f'{tag} CHECK nhvp={nh[0]} q={q:.4e} true dPhi={Pn - L0:.4e} dest={estn - est0:.4e} |d|={d.norm():.3e} nact={int((d <= lo).sum())} g={gn.numpy()} {time.time() - t0:.0f}s')
    w, wB = unpack_np(xn.numpy()); np.savez(f'runs/{tag}_qp.npz', w=w, H2_I=wB, y=y.numpy(), d=d.numpy())
nextchk = 200
while nh[0] < NH:
    # ---- gradient projection phase ----
    for gp in range(3):
        gq = gd + Hd
        act = (d <= lo) & (gq > 0)
        p = -gq * (~act)
        Hp = hvp(p); pHp = float((p * Hp).sum())
        a = float((p * p).sum()) / pHp if pHp > 0 else 1e-6
        ok = False
        for ls in range(20):
            dn = proj(d + a * p)
            if torch.equal(dn, d + a * p):
                Hdn = Hd + a * Hp
            else:
                Hdn = hvp(dn)
            qn = qv(dn, Hdn)
            if qn < q - 1e-4 * a * float((p * p).sum()) * 0 or qn < q:
                ok = True; break
            a *= 0.5
        if not ok: break
        d, Hd, q = dn, Hdn, qn
    # ---- CG phase on the face ----
    free = (d > lo)
    gq = gd + Hd; r = -gq * free; z = r / dg * free; p = z.clone(); rz = float((r * z).sum()); qstart = q; best_dec = 0.0
    for k in range(int(os.environ.get('CGMAX', '400'))):
        Hp = hvp(p) * free; pHp = float((p * Hp).sum())
        if pHp <= 0:
            log(f'{tag} negative curvature in CG pHp={pHp:.3e}'); break
        a = rz / pHp; dn = d + a * p
        if (dn < lo).any():
            # projected search along the CG step, end CG phase
            for ls in range(12):
                dc = proj(d + a * p); Hdc = hvp(dc); qc = qv(dc, Hdc)
                if qc < q: d, Hd, q = dc, Hdc, qc; break
                a *= 0.5
            break
        qold = q; d = dn; Hd = Hd + a * Hp; q = qv(d, Hd)
        dec = qold - q; best_dec = max(best_dec, dec)
        r = r - a * Hp; z = r / dg * free; rz2 = float((r * z).sum()); p = z + (rz2 / rz) * p; rz = rz2
        if nh[0] >= nextchk: nextchk += 200; hist.append((nh[0], q)); check()
        if dec < 0.02 * best_dec and k > 50: break
        if nh[0] >= NH: break
    # periodic refresh of Hd (drift)
    Hd = hvp(d); q = qv(d, Hd)
    log(f'{tag} phase end nhvp={nh[0]} q={q:.6e} free={int(free.sum())} nact={int((d <= lo).sum())} {time.time() - t0:.0f}s')
check(True)
