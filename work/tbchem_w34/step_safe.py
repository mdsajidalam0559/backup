"""Careful first-order step from the public point x0: move along the constraint-projected descent direction of
lambda_eff and simultaneously put the three gates onto their targets (1e-10 Ha-level margins), then line-search,
restoring exactly with Gauss-Newton. Keeps the best feasible point with f < f0."""
import sys
sys.argv = ['opt.py', '0']
import numpy as np
import opt
from opt import fg_all, restore, x0, save, log

f0, g0, (gf, g1, g2, g3) = fg_all(x0)
tgt = np.array([-5e-10, -5e-10, -1.5e-11])
free = x0 > 0
J = np.stack([g1, g2, g3]) * free
gff = gf * free
# projected descent direction (tangent to all three constraints)
y, *_ = np.linalg.lstsq(J.T, gff, rcond=None)
pd = -(gff - J.T @ y)
# correction moving constraints onto their targets
corr = J.T @ np.linalg.solve(J @ J.T, tgt - g0)
log(f'step: f0={f0:.12f} g0={g0} |pd|={np.linalg.norm(pd):.3e} |corr|={np.linalg.norm(corr):.3e}')
best = (f0, x0, g0)
for a in [0.0] + [10.0 ** e for e in range(-14, -3)]:
    x = np.maximum(x0 + corr + a * pd, 0.0)
    x, f, g = restore(x)
    ok = bool((g <= 0).all() and g[0] <= -4e-10 and g[1] <= -4e-10)
    log(f'  a={a:.0e}: f={f:.12f} g={g} feasible={ok} df={f - f0:+.3e}')
    if ok and f < best[0]:
        best = (f, x, g)
if best[0] < f0:
    save(best[1], 'step')
    log(f'BEST f={best[0]:.12f} (gain {f0 - best[0]:.3e}) saved state_step.npz g={best[2]}')
else:
    log('no improvement')
