"""finalize.py STATE.npz TAG : exact-model Gauss-Newton restore onto the gates (margins 5e-12/5e-12/2.7e-12), save runs/TAG_final.npz"""
import sys
state, tag = sys.argv[1], sys.argv[2]
sys.argv = ['opt.py', '0']
import numpy as np, opt
from opt import fg_all, restore, nw, nb, R, B, C
st = np.load(state); w = st['w']; wB = st['H2_I']
x = np.concatenate([np.maximum(w, 0).ravel(), np.maximum(-w, 0).ravel(), np.maximum(wB, 0).ravel(), np.maximum(-wB, 0).ravel()])
f, g, _ = fg_all(x); print(f'before: f={f:.12f} g={g}')
x, f, g = restore(x, iters=8)
print(f'restored: f={f:.12f} g={g} feasible={bool((g <= 0).all())}')
w = (x[:nw] - x[nw:2 * nw]).reshape(R, B, C); wB = (x[2 * nw:2 * nw + nb] - x[2 * nw + nb:]).reshape(R, C)
np.savez(f'runs/{tag}_final.npz', w=w, H2_I=wB)
