"""Upper bound on ANDs for separating k>=8 from k=7 at op cp after MAIN injection: one GF2 quadratic solution
(free variables 0, then greedy sparsify by trying to zero product terms), report symplectic rank/2."""
import sys, itertools, numpy as np, sim
kmx, f3, tgt, tinj, cp = sys.argv[1], 25, 29, 5247, int(sys.argv[2]); flags = [22, 23, 24, 25]
h, ops = sim.parse(kmx); nq = sim.nqubits(h, ops)
lanes = np.arange(15, 255); y = (lanes < 63).astype(np.uint8); snap = []
for mode, seed in (('zero', 0), ('one', 0), ('rand', 1)):
    s = sim.Sim(nq, mode, seed)
    for i in range(cp):
        if i == tinj: s.step(['CX', (f3, tgt), None, None, None])
        s.step(ops[i])
    snap.append(np.array([sim.unpack(s.S[q])[lanes] for q in range(nq)], np.uint8))
V = np.concatenate(snap, axis=1); Y = np.tile(y, 3)
data = [q for q in range(nq) if q not in flags and q != f3 and V[q].any()]
pairs = list(itertools.combinations(range(len(data)), 2))
def solve(cols):
    A = np.concatenate([np.array(cols).T, np.ones((len(Y), 1), np.uint8), Y[:, None]], axis=1).astype(np.uint8)
    n = A.shape[1] - 1; r = 0; piv = []
    for c in range(n):
        p = np.flatnonzero(A[r:, c])
        if len(p) == 0: continue
        p = r + p[0]; A[[r, p]] = A[[p, r]]; rows = np.flatnonzero(A[:, c]); rows = rows[rows != r]; A[rows] ^= A[r]
        piv.append(c); r += 1
        if r == len(Y): break
    if np.any((A[:, :n].sum(axis=1) == 0) & (A[:, n] == 1)): return None
    x = np.zeros(n, np.uint8)
    for i, c in enumerate(piv): x[c] = A[i, n]
    return x
# greedy: keep a set of allowed product columns; drop products while still solvable
allowed = list(range(len(pairs)))
base = [V[q] for q in data]
def cols_of(al): return base + [V[data[pairs[t][0]]] & V[data[pairs[t][1]]] for t in al]
x = solve(cols_of(allowed)); assert x is not None
used = [allowed[i] for i in range(len(allowed)) if x[len(data) + i]]
allowed = used
changed = True
while changed:
    changed = False
    for t in list(allowed):
        trial = [u for u in allowed if u != t]
        if solve(cols_of(trial)) is not None:
            allowed = trial; changed = True
x = solve(cols_of(allowed)); prods = [allowed[i] for i in range(len(allowed)) if x[len(data) + i]]
B = np.zeros((len(data), len(data)), np.uint8)
for t in prods:
    a, b = pairs[t]; B[a, b] ^= 1; B[b, a] ^= 1
# GF2 rank
M = B.copy(); r = 0
for c in range(M.shape[1]):
    p = np.flatnonzero(M[r:, c])
    if len(p) == 0: continue
    p = r + p[0]; M[[r, p]] = M[[p, r]]; rows = np.flatnonzero(M[:, c]); rows = rows[rows != r]; M[rows] ^= M[r]; r += 1
print('op', cp, 'product terms', len(prods), 'symplectic rank', r, '=> ANDs >=?', r // 2, '(upper bound for this solution)')
