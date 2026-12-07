import sys
sys.argv = ['opt.py', '0']
import numpy as np, opt
from model import Model
from opt import fg_all, log, save
mo = Model('/home/sajid/Work/google_quantum_ai/work/tbchem_oz/oz.npz')
def pack(w, wB):
    return np.concatenate([np.maximum(w,0).ravel(), np.maximum(-w,0).ravel(), np.maximum(wB,0).ravel(), np.maximum(-wB,0).ravel()])
w_oz, wB_oz = mo.w0, mo.W0 + mo.w0.sum(1)
w_hy, wB_hy = opt.m.w0, opt.m.W0 + opt.m.w0.sum(1)
best = None
for t in np.linspace(0, 1, 21):
    x = pack((1-t)*w_oz + t*w_hy, (1-t)*wB_oz + t*wB_hy)
    f, g, _ = fg_all(x)
    ok = bool((g <= 0).all())
    log(f'interp t={t:.2f} f={f:.9f} g={g} feasible={ok}')
    if ok and (best is None or f < best[0]): best = (f, t, x)
log(f'best t={best[1]} f={best[0]:.9f}')
np.save('x_interp.npy', best[2])
