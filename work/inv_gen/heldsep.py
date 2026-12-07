"""After CX(F3->tgt) at tinj: at op t0, can k>=8 vs k=7 (x=16..255, 3 modes) be separated by an affine form over wires
that are NOT touched in [t0, t1)? (they then carry it unchanged to t1). Also report the touched/untouched sets."""
import sys, numpy as np, sim
from injtest_lib import gf2_affine
kmx, f3, tgt, tinj, t0, t1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
flags = [22, 23, 24, 25]
h, ops = sim.parse(kmx); nq = sim.nqubits(h, ops)
touched = set()
for op in ops[t0:t1]: touched.update(op[1])
lanes = np.arange(15, 255); y = (lanes < 63).astype(np.uint8); snaps = []
for mode, seed in (('zero', 0), ('one', 0), ('rand', 1)):
    s = sim.Sim(nq, mode, seed)
    for i in range(t0):
        if i == tinj: s.step(['CX', (f3, tgt), None, None, None])
        s.step(ops[i])
    snaps.append(np.array([sim.unpack(s.S[q])[lanes] for q in range(nq)], np.uint8))
V = np.concatenate(snaps, axis=1); Y = np.tile(y, 3)
held = [q for q in range(nq) if q not in touched and q not in flags and V[q].any()]
print('untouched non-flag live wires in [%d,%d):' % (t0, t1), held)
print('separable (affine over held wires):', gf2_affine(V[held].T, Y) if held else None)
allw = [q for q in range(nq) if q not in flags and V[q].any()]
print('separable (affine over all non-flag wires):', gf2_affine(V[allw].T, Y))
