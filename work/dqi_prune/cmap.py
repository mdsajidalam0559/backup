"""Locate model quantities (bitwise) on circuit wires at checkpoints, over 2048 shots."""
import numpy as np, pickle, os
import cfeat
from fail_ana import shot
S = 2048; TS = [22000000, 25000000, 27000000, 28000000, 29000000, 30000000, 31000000, 32400000]
d = np.fromfile('runs/map.probe', dtype=np.uint64).reshape(8, 900, 32)
wires = np.unpackbits(d.view(np.uint8).reshape(8, 900, 256), axis=2, bitorder='little').astype(bool)  # (8,900,2048)
cache = 'runs/map_q.pkl'
if os.path.exists(cache): QS = pickle.load(open(cache, 'rb'))
else:
    QS = []
    for s in range(S):
        k, pos, val = shot('runs/map.meta', 0, s)
        QS.append((k, cfeat.quantities(pos, val) if k >= 18 else None))
    pickle.dump(QS, open(cache, 'wb'))
good = np.array([q is not None for k, q in QS])
keys = sorted({key for k, q in QS if q for key in q if key[0] in ('jet', 'tail', 'A', 'B', 'lead', 'q0', 'q1')})
# heads by absolute index
for k, q in QS:
    pass
def vec(key, bit):
    v = np.zeros(S, bool)
    for s, (k, q) in enumerate(QS):
        if q is not None and key in q: v[s] = (q[key] >> bit) & 1
    return v
for ti, T in enumerate(TS):
    W = wires[ti][:, good]; found = {}
    for key in keys:
        hits = 0
        for bit in range(12):
            v = vec(key, bit)[good]
            if v.sum() < 50: continue
            m = np.flatnonzero((W == v).all(1))
            if len(m): hits += 1
        if hits >= 10: found.setdefault(key[0], []).append(key[1])
    print(T, {k: (len(v), min(v), max(v)) for k, v in found.items()})
