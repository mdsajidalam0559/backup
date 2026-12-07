"""Forward-only injection test on a raw FC emit: CX(F3 -> Z0) at op T_INJ, then at checkpoints test whether F3=[k>=8]
is an affine function (GF2, with constant) of the live wires other than the F3 wire. Lanes: all 63 x<64 + 30000 random.
Also the reference (no injection) for comparison. Zero-outcome mode."""
import sys, numpy as np, sim
kmx, f3, z0, tinj = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
cps = [int(a) for a in sys.argv[5].split(',')]
h, ops = sim.parse(kmx); nq = sim.nqubits(h, ops)
rng = np.random.default_rng(5)
lanes = np.r_[np.arange(63), rng.choice(np.arange(63, sim.NX), 30000, replace=False)]
F3 = (lanes < 63).astype(np.uint8)
def gf2_affine(M, y):
    """M: (L, w) 0/1, y: (L,). Solve y = M a + c over GF2. Returns True/False."""
    A = np.concatenate([M, np.ones((M.shape[0], 1), np.uint8), y[:, None]], axis=1).astype(np.uint8)
    r = 0; ncol = A.shape[1] - 1
    for c in range(ncol):
        piv = np.flatnonzero(A[r:, c])
        if len(piv) == 0: continue
        p = r + piv[0]; A[[r, p]] = A[[p, r]]
        rows = np.flatnonzero(A[:, c]); rows = rows[rows != r]
        A[rows] ^= A[r]
        r += 1
        if r == A.shape[0]: break
    # inconsistent if a row is zero in coefficients but 1 in rhs
    return not np.any((A[:, :ncol].sum(axis=1) == 0) & (A[:, ncol] == 1))
for inj in (False, True):
    s = sim.Sim(nq, 'zero', 0); res = []
    for i, op in enumerate(ops):
        if inj and i == tinj:
            s.step(['CX', (f3, z0), None, None, None])
        if i in cps:
            V = np.array([sim.unpack(s.S[q])[lanes] for q in range(nq)], np.uint8)
            live = [q for q in range(nq) if q != f3 and V[q].any()]
            ok = gf2_affine(V[live].T, F3)
            res.append(f'{i}:{"AFF" if ok else "no"}({len(live)})')
        s.step(op)
        if i > max(cps): break
    print('inject' if inj else 'ref   ', ' '.join(res), flush=True)
