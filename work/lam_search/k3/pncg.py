"""Projected, preconditioned Newton-CG for bound-constrained (x>=0) smooth problems with autograd HVPs."""
import time, math, numpy as np, torch


def pncg(fun, x0, precond=None, prep=None, iters=50, cg_max=200, cg_tol=0.05, log=print, tag='', seconds=1e9, gtol=1e-9, report=None, repack=None):
    """fun(xt)->scalar. precond(v, free)->M^{-1} v (must return 0 on non-free). prep(x, free): refresh preconditioner."""
    x = x0.clone(); t0 = time.time(); tau = 0.0; hist = []
    def fval(xv):
        with torch.no_grad():
            v = fun(xv).item()
        return v if math.isfinite(v) else float('inf')
    for it in range(iters):
        if repack is not None: x = repack(x)
        xr = x.clone().requires_grad_(True)
        L = fun(xr)
        g, = torch.autograd.grad(L, xr, create_graph=True)
        gd = g.detach()
        free = ~((x <= 0) & (gd >= 0))
        r = -gd * free
        gn = r.norm().item()
        if gn < gtol: break
        if prep is not None: prep(x, free)
        Minv = (lambda v: precond(v, free)) if precond is not None else (lambda v: v)
        def hvp(v):
            hv, = torch.autograd.grad(g, xr, grad_outputs=v, retain_graph=True)
            return hv * free + tau * v
        d = torch.zeros_like(x); z = Minv(r); p = z.clone(); rz = (r * z).sum(); rz0 = rz.item()
        ncg = 0; negc = False
        for k in range(cg_max):
            Hp = hvp(p); ncg += 1
            pHp = (p * Hp).sum()
            if pHp <= 0:
                negc = True
                if k == 0: d = p.clone()
                break
            a = rz / pHp
            d = d + a * p; r = r - a * Hp
            z = Minv(r); rz2 = (r * z).sum()
            if rz2.item() < cg_tol ** 2 * rz0: break
            p = z + (rz2 / rz) * p; rz = rz2
        res_red = math.sqrt(max(rz2.item() if not negc else rz0, 0) / rz0)
        f0 = L.item(); slope = (gd * d).sum().item(); al = 1.0; ok = False
        for ls in range(40):
            xn = torch.clamp(x + al * d, min=0.0)
            fn = fval(xn)
            if fn < f0 - 1e-4 * al * abs(min(slope, 0.0)) and fn < f0:
                ok = True; break
            al *= 0.5
        if not ok:
            tau = max(10 * tau, 1e-6)
            log(f'{tag} it {it}: line search failed (|pg|={gn:.2e}, cg={ncg}), tau->{tau:.1e}')
            if tau > 1e3: break
            continue
        x = xn
        if negc: tau = max(4 * tau, 1e-8)
        elif al == 1.0: tau = tau / 10 if tau > 1e-12 else 0.0
        extra = report(x) if report else ''
        log(f'{tag} it {it}: L={fn:.12f} dL={fn - f0:.2e} |pg|={gn:.2e} cg={ncg} res={res_red:.1e} negc={negc} al={al:.3g} tau={tau:.0e} nfree={int(free.sum())} {extra} {time.time() - t0:.0f}s')
        hist.append(fn)
        if time.time() - t0 > seconds: break
    return x
