import numpy as np
from sim75 import *
from rotlp import extract, solve
h, ops = parse('base.kmx')
xs = sample_x(1 << 18)
rot, B, ph = extract(ops, xs)
d, m1 = solve(xs, B, ph, verbose=False)
m0, e0 = margins(xs, ph)
tol = m0 + np.abs(e0)
e = e0 + (B.astype(np.int64) * d).sum(1)
m = tol - np.abs(e)
o = np.argsort(m)[:40]
print('LP margin', m1)
for i in o: print(xs[i], m[i], tol[i], e[i], ''.join(map(str, B[i])))
