"""Inject CX(f3->tgt) at op tinj; at op tend compare the word (wires listed, LSB first, Y = sum w_j 2^j) of the 63 special
lanes with the reference run; also test F3 affine at tend and pair distinguishability. Zero mode."""
import sys, numpy as np, sim
from injtest_lib import gf2_affine
kmx, f3, tgt, tinj, tend = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
word = [int(a) for a in sys.argv[6].split(',')]; flags = [22, 23, 24, 25]
h, ops = sim.parse(kmx); nq = sim.nqubits(h, ops)
rng = np.random.default_rng(5)
lanes = np.r_[np.arange(63), rng.choice(np.arange(63, sim.NX), 30000, replace=False)]
out = {}
for inj in (False, True):
    s = sim.Sim(nq, 'zero', 0)
    for i in range(tend):
        if inj and i == tinj: s.step(['CX', (f3, tgt), None, None, None])
        s.step(ops[i])
    V = np.array([sim.unpack(s.S[q]) for q in range(nq)], np.int64)
    Y = sum(V[w] << j for j, w in enumerate(word))
    out[inj] = (V, Y)
V0, Y0 = out[False]; V1, Y1 = out[True]
sp = np.arange(63)
d = (Y1[sp] - Y0[sp]); rel = np.abs(d) / np.maximum(Y0[sp], 1)
print('word diff on special lanes: nonzero %d/63, max |dY| %d, max rel %.3e (tol rel 2^-24 = %.3e)' % ((d != 0).sum(), np.abs(d).max(), rel.max(), 2**-24))
print('non-special lanes changed:', int((V1[:, 63:] != V0[:, 63:]).any(axis=0).sum()))
live = [q for q in range(nq) if q != f3 and V1[q][lanes].any()]
F3 = (lanes < 63).astype(np.uint8)
print('F3 affine in other live wires at tend:', gf2_affine(V1[live][:, lanes].T.astype(np.uint8), F3))
ys = np.arange(16, 64); a = ys - 1; b = 4 * ys - 1
other = [q for q in range(nq) if q not in flags]
print('pairs distinguishable w/o flags:', int((V1[other][:, a] != V1[other][:, b]).any(axis=0).sum()), '/ 48')
pw = [q for q in other if (V1[q, a] != V1[q, b]).any()]
print('wires distinguishing pairs at tend:', pw)
import itertools
cols = [V1[q][lanes] for q in live] + [V1[p][lanes] & V1[q][lanes] for p, q in itertools.combinations(live, 2)]
print('F3 quadratic in live wires at tend:', gf2_affine(np.array(cols, np.uint8).T, F3), '(cols %d)' % len(cols))
