"""affspan.py T1 T2 ... -- at each time, which busy wires lie in the affine GF(2) span of the other busy wires
(sample lanes, modes zero+rand). Also report rank deficiency."""
import sys, numpy as np
from sim75 import parse, Sim, sample_x
h, ops = parse('base_c.kmx')
times = sorted(int(t) for t in sys.argv[1:])
xs = sample_x(3000, seed=21)
sims = [Sim(xs, 37, m, s) for m, s in (('zero', 0), ('rand', 1), ('rand', 2))]

def rank2(M):
    M = M.copy(); r = 0; rows, cols = M.shape
    for c in range(cols):
        p = np.flatnonzero(M[r:, c])
        if len(p) == 0: continue
        p = p[0] + r; M[[r, p]] = M[[p, r]]
        nz = np.flatnonzero(M[:, c]); nz = nz[nz != r]
        M[nz] ^= M[r]
        r += 1
        if r == rows: break
    return r

ti = 0
for i, op in enumerate(ops):
    for s in sims: s.step(i, op)
    if ti < len(times) and i == times[ti]:
        ti += 1
        V = np.concatenate([np.stack([s.unpack(s.S[q]) for q in range(37)]) for s in sims], axis=1).astype(np.uint8)
        busy = [q for q in range(37) if V[q].any()]
        ones = np.ones((1, V.shape[1]), np.uint8)
        full = rank2(np.concatenate([V[busy], ones]))
        dep = [q for q in busy if rank2(np.concatenate([V[[b for b in busy if b != q]], ones])) == full - 0 and True]
        dep = [q for q in busy if rank2(np.concatenate([V[[b for b in busy if b != q]], ones])) == full]
        print(i, 'busy', len(busy), 'rank(+1)', full, 'affinely dependent wires', dep, flush=True)
