"""kdep.py -- does the data (wires other than k wires 13,17,28) depend on k for fixed n? Compare x and 4x (same n).
Print, at sampled times, the wires that differ between x and 4x lanes (zero mode and rand mode same seed per pair?)."""
import numpy as np
from sim75 import parse, Sim
h, ops = parse('base_c.kmx')
rng = np.random.default_rng(3)
import os; lo_ = int(os.environ["LO"]); xa = rng.integers(lo_, 4 * lo_, 2000)
xs = np.concatenate([xa, 4 * xa])
M = len(xa)
times = list([2000, 5000, 7500, 12000, 20000, 30000, 35500])
s = Sim(xs, 37, 'zero', 0)
res = {}
for i, op in enumerate(ops):
    s.step(i, op)
    if i in times:
        diff = []
        for q in range(37):
            v = s.unpack(s.S[q])
            if (v[:M] != v[M:]).any(): diff.append((q, round(float((v[:M] != v[M:]).mean()), 2)))
        print(i, diff, flush=True)
