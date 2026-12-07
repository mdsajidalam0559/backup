import sys, numpy as np
from sim75 import *
h0, base = parse('base.kmx'); h1, cand = parse(sys.argv[1])
xs = sample_x(1 << int(sys.argv[2]) if len(sys.argv) > 2 else 1 << 18, seed=21)
for mode, seed in (('zero',0),('one',0),('rand',1),('rand',2),('rand',3),('rand',4)):
    a = Sim(xs, 36, mode, seed).run(base, count=True); b = Sim(xs, 36, mode, seed).run(cand, count=True)
    ta = sum(int(a.fires[i]) for i,o in enumerate(base) if o[0] in TOF)/a.N; tb = sum(int(b.fires[i]) for i,o in enumerate(cand) if o[0] in TOF)/b.N
    xok, dirty = b.final_ok(); same = np.array_equal(a.phase(), b.phase())
    print(f'{mode}{seed}: N {b.N} x_ok {xok} dirty {dirty} phase_identical {same} tof/shot base {ta:.5f} cand {tb:.5f} diff {ta-tb:.5f}', flush=True)
