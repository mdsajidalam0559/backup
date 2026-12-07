import sys
sys.argv = ['opt.py', '0']
import numpy as np, opt, restore as R
x, f, g, ok = R.restore(opt.x0.copy())
opt.log(f'restore from hyb: f={f:.12f} g={g} ok={ok}')
if ok: opt.save(x, 'rs0')
