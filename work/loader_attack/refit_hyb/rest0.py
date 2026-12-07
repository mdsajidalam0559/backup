"""Damped Gauss-Newton restore of the hybrid point (our v6 W/H2_I on ozertuu's words) onto tight targets."""
import sys
import numpy as np
sys.argv = ['opt.py', '0']
import opt  # noqa: E402,F401
from opt import x0, save, log  # noqa: E402
import restore as R  # noqa: E402

R.TGT = np.array([-5e-10, -5e-10, -3e-12])
x, f, g, ok = R.restore(x0.copy(), iters=80)
log(f'rest0: f={f:.12f} g={g} ok={ok}')
if ok:
    save(x, 'istep')
