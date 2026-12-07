"""Busy wires (k=0 lanes, 3 modes) over FC raw emit's MAIN (ops lo..hi); label roles; print width histogram and the
busy set at the widest ops, plus which wires are busy throughout."""
import sys, numpy as np, sim
path, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
h, ops = sim.parse(path); nq = sim.nqubits(h, ops)
x = np.arange(1, sim.NX + 1); b = np.zeros(sim.W * 64, np.uint8); b[:sim.NX] = x >= (1 << 20)
M = np.packbits(b, bitorder='little').view(np.uint64)
role = {}
for q in [29, 27, 35, 31] + list(range(0, 15)) + [26]: role[q] = 'U'
for q in range(15, 22): role[q] = 'v'
for q in range(22, 26): role[q] = 'F'
busy_any = np.zeros((hi - lo, nq), bool)
for mode, seed in (('zero', 0), ('one', 0), ('rand', 1)):
    s = sim.Sim(nq, mode, seed)
    for i, op in enumerate(ops[:hi]):
        s.step(op)
        if i >= lo:
            busy_any[i - lo] |= ((s.S & M) != 0).any(axis=1)
w = busy_any.sum(axis=1)
print('width hist (k=0 lanes):', {int(a): int((w == a).sum()) for a in np.unique(w)})
always = [q for q in range(nq) if busy_any[:, q].all()]
print('busy at every MAIN op:', ['q%d%s' % (q, role.get(q, '?')) for q in always])
mx = w.max(); idx = np.flatnonzero(w == mx)
print('ops at max %d: %d (first %d last %d)' % (mx, len(idx), idx[0] + lo, idx[-1] + lo))
from collections import Counter
c = Counter()
for i in idx:
    for q in np.flatnonzero(busy_any[i]):
        if q not in always: c['q%d%s' % (q, role.get(q, '?'))] += 1
print('non-permanent wires at the peak ops (count of peak ops):', dict(c.most_common()))
