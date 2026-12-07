import numpy as np
from sim75 import *
h, ops = parse('base.kmx')
xs = sample_x(1 << 13)
live = np.zeros((len(ops), 37), bool)
for mode, seed in (('rand', 1), ('rand', 2), ('zero', 0)):
    s = Sim(xs, 37, mode, seed)
    def hook(i, sm):
        live[i] |= (sm.S & sm.pad).any(1)
    s.run(ops, hook=hook)
# a wire is "busy" between first nonzero and last nonzero within each continuous live interval; count live wires
cnt = live.sum(1)
print('max simultaneously nonzero wires', cnt.max(), 'ops at max', (cnt == cnt.max()).sum())
for w in range(37):
    print(w, 'live frac %.3f' % live[:, w].mean())
np.save('live_base.npy', live)
