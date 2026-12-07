"""wmap.py KMX OUT.npz [NSAMPLE] -- busy mask (bit w = wire nonzero on some lane in some HMR mode) after each op,
plus static Toffoli prefix count. Modes zero/one/rand1/rand2 run in lockstep on a sample of x."""
import sys, time
import numpy as np
from sim75 import parse, Sim, sample_x, TOF

src, out = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1 << 13
h, ops = parse(src)
xs = sample_x(n, seed=11)
sims = [Sim(xs, 37, m, s) for m, s in (('zero', 0), ('one', 0), ('rand', 1), ('rand', 2))]
busy = np.zeros(len(ops), np.uint64)
wb = [0] * 37
for w in range(22):
    wb[w] = 1
t0 = time.time()
for i, op in enumerate(ops):
    for s in sims:
        s.step(i, op)
    if op[0] not in ('PUSH_CONDITION', 'POP_CONDITION', 'Z', 'CZ', 'CCZ', 'Z_POW', 'NEG', 'BIT_INVERT'):
        for w in op[1]:
            wb[w] = int(any((s.S[w] & s.pad).any() for s in sims))
    busy[i] = sum(b << w for w, b in enumerate(wb))
tof = np.cumsum([op[0] in TOF for op in ops])
np.savez(out, busy=busy, tof=tof, xs=xs)
w = np.array([bin(int(b)).count('1') for b in busy])
print('N', len(xs), 'ops', len(ops), 'max width', w.max(), 'ops@37', (w == 37).sum(), 'ops@36', (w == 36).sum(),
      '%.0fs' % (time.time() - t0))
for s in sims:
    print(s.mode, s.final_ok())
