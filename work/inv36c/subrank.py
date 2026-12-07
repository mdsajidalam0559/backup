"""subrank.py LO HI T.. -- affine rank of the non-k wires on lanes x in [LO,HI) (modes zero, rand1, rand2).
Deficiency > 0 means an affine marker relation exists on that subset (needed to park a k bit, cf. inv36b L2)."""
import sys, numpy as np
from sim75 import parse, Sim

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

h, ops = parse('base_c.kmx')
lo, hi = int(sys.argv[1]), int(sys.argv[2]); times = sorted(int(t) for t in sys.argv[3:])
xs = np.arange(lo, hi)
sims = [Sim(xs, 37, m, s) for m, s in (('zero', 0), ('rand', 1), ('rand', 2))]
K = (13, 17, 28)
ti = 0
for i, op in enumerate(ops):
    for s in sims: s.step(i, op)
    if ti < len(times) and i == times[ti]:
        ti += 1
        V = np.concatenate([np.stack([s.unpack(s.S[q]) for q in range(37)]) for s in sims], axis=1).astype(np.uint8)
        busy = [q for q in range(37) if V[q].any() and q not in K]
        r = rank2(np.concatenate([V[busy], np.ones((1, V.shape[1]), np.uint8)]))
        print(i, 'non-k busy', len(busy), 'affine rank', r, 'deficiency', len(busy) + 1 - r, flush=True)
