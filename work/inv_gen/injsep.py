"""Saturating-code test: after injecting CX(F3 -> tgt) at op tinj, can k>=8 be separated from k=7 lanes (x in [16,256))
by an AFFINE function of the non-flag wires, or by one AND of two affine forms? Checkpoints cps. Zero + one + rand modes
merged as separate lane copies."""
import sys, itertools, numpy as np, sim
from injtest_lib import gf2_affine
kmx, f3, tgt, tinj = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
cps = [int(a) for a in sys.argv[5].split(',')]; flags = [int(a) for a in sys.argv[6].split(',')]
h, ops = sim.parse(kmx); nq = sim.nqubits(h, ops)
lanes = np.arange(15, 255)          # x = 16..255 : k = 8..10 for x<64, k=7 for x>=64
y = (lanes < 63).astype(np.uint8)
snaps = {c: [] for c in cps}
for mode, seed in (('zero', 0), ('one', 0), ('rand', 1)):
    s = sim.Sim(nq, mode, seed)
    for i, op in enumerate(ops):
        if i > max(cps): break
        if i == tinj and tinj >= 0: s.step(['CX', (f3, tgt), None, None, None])
        if i in snaps:
            snaps[i].append(np.array([sim.unpack(s.S[q])[lanes] for q in range(nq)], np.uint8))
        s.step(op)
for c in cps:
    V = np.concatenate(snaps[c], axis=1); Y = np.tile(y, 3)
    data = [q for q in range(nq) if q not in flags and q != f3 and V[q].any()]
    aff = gf2_affine(V[data].T, Y)
    single = [q for q in data if (V[q] == Y).all() or (V[q] == 1 - Y).all()]
    quad = None
    if not aff:
        cols = [V[q] for q in data] + [V[p] & V[q] for p, q in itertools.combinations(data, 2)]
        quad = gf2_affine(np.array(cols).T, Y)
    print(c, 'data wires', len(data), 'single', single, 'affine', aff, 'quadratic', quad, flush=True)
# sparse search: affine + ONE product of two wires (rithvik's form q18 AND q20 is a special case)
for c in cps:
    V = np.concatenate(snaps[c], axis=1); Y = np.tile(y, 3)
    data = [q for q in range(nq) if q not in flags and q != f3 and V[q].any()]
    hits = []
    for p, q in itertools.combinations(data + [None], 2):
        if q is None: continue
        cols = [V[w] for w in data] + [V[p] & V[q]]
        if gf2_affine(np.array(cols).T, Y): hits.append((p, q))
    print(c, 'affine + one wire product: %d pairs' % len(hits), hits[:8], flush=True)
