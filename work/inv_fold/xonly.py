"""Are top-level wire values independent of HMR outcomes?  Run 2 lane sims with the same x but different outcome
seeds; report ops where top-level wires differ."""
import numpy as np
from lanesim import LaneSim, sim
hdr, ops = sim.parse('v9.kmx')
a = LaneSim(nl=2048, seed=7); b = LaneSim(nl=2048, seed=7)
b.rng = np.random.default_rng(999)
bad = 0; first = None
for i, op in enumerate(ops):
    if len(a.stack) == 1 and a.W[:37] != b.W[:37]:
        bad += 1
        if first is None: first = i
    a.step(op, i); b.step(op, i)
print('top-level moments with outcome-dependent wires:', bad, 'first at', first)
a = LaneSim(nl=2048, seed=7); b = LaneSim(nl=2048, seed=7)
b.rng = np.random.default_rng(999)
prev = False; runs = []
for i, op in enumerate(ops):
    d = len(a.stack) == 1 and a.W[:37] != b.W[:37]
    if d and not prev: st = i
    if prev and not d and len(a.stack) == 1: runs.append((st + 1, i + 1, [q for q in range(37) if a.W[q] != b.W[q]] if False else None))
    if len(a.stack) == 1: prev = d
    a.step(op, i); b.step(op, i)
print(runs[:30])
