"""Primal-dual interior-point Newton-CG for  min Phi(x), x>=0  (Phi = AL in split variables, recentred model).
ipm.py TAG init MU0 MUEND NEWTON_PER_MU CGMAX SECONDS"""
import os, sys, time, math, numpy as np, torch
import alp
from alp import FM, pack, unpack_np, evalx, Y0, nw, nb, R, B, C


def ipm(x, y, muAL, mu0, mu_end, n_per_mu, cgmax, seconds, log=print, tag='', shrink=0.3, z=None):
    yt, mut = torch.tensor(y), torch.tensor(muAL); t0 = time.time()
    def phi(v):
        f, g = evalx(v)
        return f + (0.5 * mut * torch.clamp(g + yt / mut, min=0) ** 2 - yt ** 2 / (2 * mut)).sum()
    n = x.numel(); mu = mu0
    # interior start
    xr = x.clone().requires_grad_(True); g0, = torch.autograd.grad(phi(xr), xr)
    if z is None:
        z = torch.where(x > 0, mu / x.clamp(min=1e-300), g0.clamp(min=1e-3))
        x = torch.where(x > 0, x, mu / z)
        z = torch.maximum(z, torch.full_like(z, 1e-12))
    with torch.no_grad(): log(f'{tag} start: Phi={phi(x).item():.10f} (interior shift), n={n}, mu0={mu:.1e}')
    best = None; tau_reg = 0.0
    while True:
        for it in range(n_per_mu):
            xr = x.clone().requires_grad_(True); P = phi(xr)
            g, = torch.autograd.grad(P, xr, create_graph=True); gd = g.detach()
            sig = z / x
            rhs = -(gd - mu / x)
            # Hutchinson diagonal (few probes) for preconditioner, refreshed each Newton step
            def hvp(v):
                hv, = torch.autograd.grad(g, xr, grad_outputs=v, retain_graph=True); return hv
            dg = torch.zeros_like(x)
            for _ in range(4):
                s = torch.randint(0, 2, x.shape, dtype=torch.float64) * 2 - 1
                dg += s * hvp(s)
            dg = (dg / 4).abs().clamp(min=1e-2)
            Minv = 1.0 / (dg + sig + tau_reg)
            A = lambda v: hvp(v) + (sig + tau_reg) * v
            d = torch.zeros_like(x); r = rhs.clone(); zc = Minv * r; p = zc.clone(); rz = (r * zc).sum(); rz0 = rz.item(); k = 0; negc = False
            for k in range(1, cgmax + 1):
                Ap = A(p); pAp = (p * Ap).sum()
                if pAp <= 0: negc = True; break
                a = rz / pAp; d = d + a * p; r = r - a * Ap; zc = Minv * r; rz2 = (r * zc).sum()
                if rz2.item() < 1e-6 * rz0: break
                p = zc + (rz2 / rz) * p; rz = rz2
            if negc and k == 1: d = Minv * rhs
            dz = -z + mu / x - sig * d
            # fraction to boundary
            def fmax(v, dv):
                m = dv < 0
                return min(1.0, 0.995 * (v[m] / -dv[m]).min().item()) if m.any() else 1.0
            ap = fmax(x, d); ad = fmax(z, dz)
            # backtracking on barrier merit
            with torch.no_grad():
                def merit(v): 
                    val = phi(v).item() - mu * torch.log(v).sum().item()
                    return val if math.isfinite(val) else float('inf')
                m0 = merit(x); slope = ((gd - mu / x) * d).sum().item(); al = ap; ok = False
                for ls in range(25):
                    xn = x + al * d; mn = merit(xn)
                    if mn < m0 + 1e-4 * al * min(slope, 0): ok = True; break
                    al *= 0.5
                if ok:
                    x = xn; z = (z + ad * dz).clamp(min=1e-300)
                    # keep z near mu/x (safeguard)
                    z = torch.minimum(torch.maximum(z, 0.01 * mu / x), 100 * mu / x)
                    tau_reg = tau_reg / 4 if tau_reg > 1e-10 else 0.0
                else:
                    tau_reg = max(10 * tau_reg, 1e-4)
                P1 = phi(x).item(); f, gg = evalx(x)
                kkt = (gd - z).norm().item()
            log(f'{tag} mu={mu:.1e} it {it}: Phi={P1:.10f} est={f.item() + float(y @ gg.numpy()):.10f} g={np.array2string(gg.numpy(), precision=2)} cg={k}{"N" if negc else ""} res={math.sqrt(max(rz2.item(), 0) / rz0) if k > 0 and not negc else -1:.1e} ap={ap:.2g} al={al:.2g} ok={ok} |g-z|={kkt:.2e} gap={float((x * z).sum()):.2e} nsmall={int((x < 1e-7).sum())} {time.time() - t0:.0f}s')
            if time.time() - t0 > seconds: return x, z, mu
        if mu <= mu_end: return x, z, mu
        mu = max(mu * shrink, mu_end)


if __name__ == '__main__':
    tag = sys.argv[1]; os.makedirs('runs', exist_ok=True)
    lf = open(f'runs/{tag}.log', 'a')
    def log(s):
        print(s, flush=True); lf.write(s + '\n'); lf.flush()
    y = Y0.copy(); muAL = np.full(3, float(os.environ.get('MU', '1e4'))); z = None
    if sys.argv[2] != '-':
        st = np.load(sys.argv[2])
        if 'x' in st.files: x = torch.tensor(st['x']); z = torch.tensor(st['z']); y = st['y']
        else: x = torch.tensor(pack(st['w'], st['H2_I']))
    else:
        x = torch.tensor(pack(FM.w0, FM.W0 + FM.w0.sum(1)))
    x, z, mu = ipm(x, y, muAL, float(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]), float(sys.argv[7]), log=log, tag=tag, z=z)
    w, wB = unpack_np(x.numpy()); np.savez(f'runs/{tag}_state.npz', w=w, H2_I=wB, y=y, x=x.numpy(), z=z.numpy(), mu=mu)
