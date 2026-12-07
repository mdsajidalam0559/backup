"""Projected Newton-CG (bounds x>=lo or free) with autograd Hessian-vector products."""
import time, math, numpy as np, torch


def newton_cg(fun, x0, lower=None, iters=50, cg_max=200, log=print, tag='', seconds=1e9, gtol=1e-10, report=None):
    """fun(xt)->scalar tensor. x0 torch tensor. lower: None (free) or scalar bound (x>=lower)."""
    x = x0.clone(); t0 = time.time(); tau = 0.0
    def fval(xv):
        with torch.no_grad(): return fun(xv).item()
    for it in range(iters):
        xr = x.clone().requires_grad_(True)
        L = fun(xr)
        g, = torch.autograd.grad(L, xr, create_graph=True)
        gd = g.detach()
        if lower is not None:
            free = ~((x <= lower) & (gd > 0))
        else:
            free = torch.ones_like(x, dtype=torch.bool)
        r = -gd * free
        gn = r.norm().item()
        if gn < gtol: break
        def hvp(v):
            hv, = torch.autograd.grad(g, xr, grad_outputs=v, retain_graph=True)
            return hv * free + tau * v
        # Steihaug CG
        d = torch.zeros_like(x); p = r.clone(); rr = (r * r).sum(); r0 = rr.sqrt()
        eta = min(0.1, math.sqrt(gn)) * r0 * 0.1
        ncg = 0; negc = False
        for k in range(cg_max):
            Hp = hvp(p); ncg += 1
            pHp = (p * Hp).sum()
            if pHp <= 1e-14 * (p * p).sum():
                negc = True
                if k == 0: d = p.clone()
                break
            a = rr / pHp
            d = d + a * p; r = r - a * Hp
            rr2 = (r * r).sum()
            if rr2.sqrt() < eta: break
            p = r + (rr2 / rr) * p; rr = rr2
        # projected backtracking
        f0 = L.item(); slope = (gd * d).sum().item(); al = 1.0; ok = False
        for ls in range(30):
            xn = x + al * d
            if lower is not None: xn = torch.clamp(xn, min=lower)
            fn = fval(xn)
            if math.isfinite(fn) and fn <= f0 + 1e-4 * al * min(slope, 0.0) and fn < f0:
                ok = True; break
            al *= 0.5
        if not ok:
            tau = max(10 * tau, 1e-6)
            log(f'{tag} it {it}: line search failed, tau->{tau:.1e}')
            if tau > 1e6: break
            continue
        x = xn
        if al < 0.1 or negc: tau = max(4 * tau, 1e-8)
        else: tau = tau / 4 if tau > 1e-12 else 0.0
        extra = report(x) if report else ''
        log(f'{tag} it {it}: L={fn:.12f} |pg|={gn:.2e} cg={ncg} negc={negc} al={al:.3g} tau={tau:.1e} nfree={int(free.sum())} {extra} {time.time() - t0:.0f}s')
        if time.time() - t0 > seconds: break
    return x
