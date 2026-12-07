import numpy as np
from lanesim import LaneSim, sim, zclass, popc
hdr, ops = sim.parse('v9.kmx')
G = {1: [32661, 32662, 32663, 32665, 32674], 2: [34340, 34341, 34342, 34344, 34355], 3: [35286, 35289, 35290, 35292, 35296, 35477]}
idx = {i - 1: g for g, l in G.items() for i in l}
s = LaneSim(nl=2048)
acc = {g: np.zeros(s.n, np.int64) for g in G}
snap = {}
for i, op in enumerate(ops):
    if i in idx:
        g = idx[i]
        before = s.phase.copy()
        snap[i] = (s.mask(op), s.W[op[1][0]])
        s.step(op, i)
        acc[g] = (acc[g] + s.phase - before) % 8
        continue
    s.step(op, i)
def bits(v):
    return np.unpackbits(np.frombuffer(v.to_bytes((s.n + 7) // 8, 'little'), np.uint8), bitorder='little')[:s.n].astype(np.int64)
for g, l in G.items():
    vals = sorted(set(acc[g].tolist()))
    print('gadget', g, 'net phase values (pi/4 units):', vals, 'counts', np.bincount(acc[g], minlength=8))
