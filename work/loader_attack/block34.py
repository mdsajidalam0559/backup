"""Words 3+4 joint block after a linear staircase on words 0..2 (13-row reduced model, k from argv).

Unknowns: beta_j in F^10 (fan-out of earlier products on the 10 outputs of words 3,4) and K = span of n Kronecker pairs
e_j (x) {y1_j, y2_j} (e in F^10, y in F^13). Feasible iff for every functional phi in Lambda = K^perp and every high
column h: phi(T_h) = sum_j beta_j . (Phi m_{j,h}). Local search over K maximising the number of Lambda-basis
functionals that can be satisfied together (greedy consistent prefix); success when all q are satisfied.
Usage: python block34.py K n [seconds] [seed]
"""
import sys
import time
import numpy as np
from tensor import mixed

K = int(sys.argv[1]); NNEW = int(sys.argv[2])
TLIM = float(sys.argv[3]) if len(sys.argv) > 3 else 600
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 0
rng = np.random.default_rng(SEED)
LOWKEEP = [i for i in range(15) if i + 1 not in (7, 14)]
T = mixed(K)[:, LOWKEEP, :]
NL, NH = len(LOWKEEP), 75
OUTS = {w: [w * 7 + b for b in range(1, 6)] for w in range(5)}


def pack(M):
    m, n = M.shape
    W = (n + 63) // 64
    P = np.zeros((m, W * 64), np.uint8)
    P[:, :n] = M
    return np.packbits(P.reshape(m, W, 64)[:, :, ::-1], axis=2, bitorder='big').view('>u8').reshape(m, W).astype(np.uint64)


def eliminate(R, ncols, start_row=0):
    """in-place row echelon on packed rows; returns rank."""
    m = R.shape[0]
    r = 0
    for c in range(ncols):
        wd, bt = c // 64, np.uint64(c % 64)
        col = (R[r:, wd] >> bt) & np.uint64(1)
        nz = np.nonzero(col)[0]
        if len(nz) == 0:
            continue
        p = r + nz[0]
        if p != r:
            R[[r, p]] = R[[p, r]]
        mask = ((R[:, wd] >> bt) & np.uint64(1)).astype(bool)
        mask[r] = False
        R[mask] ^= R[r]
        r += 1
        if r == m:
            break
    return r


def solve(A, b):
    m, n = A.shape
    R = pack(np.concatenate([A, b[:, None]], axis=1))
    eliminate(R, n)
    wd, bt = n // 64, np.uint64(n % 64)
    rhs = ((R[:, wd] >> bt) & np.uint64(1))
    # consistent iff no row with zero coefficients and rhs 1
    coef = R.copy()
    coef[:, wd] &= ~(np.uint64(1) << bt)
    if n % 64 == 0:
        pass
    zero = ~coef.any(axis=1)
    return not bool((zero & (rhs == 1)).any())


def nullspace_rows(M):
    """basis of {x : M x = 0} over GF(2); M (m x n) uint8."""
    m, n = M.shape
    A = M.copy() % 2
    piv = []
    r = 0
    for c in range(n):
        p = np.nonzero(A[r:, c])[0]
        if len(p) == 0:
            continue
        p = r + p[0]
        A[[r, p]] = A[[p, r]]
        idx = np.nonzero(A[:, c])[0]
        idx = idx[idx != r]
        A[idx] ^= A[r]
        piv.append(c)
        r += 1
        if r == m:
            break
    free = [c for c in range(n) if c not in piv]
    out = []
    for f in free:
        x = np.zeros(n, np.uint8)
        x[f] = 1
        for i, c in enumerate(piv):
            x[c] = A[i, f]
        out.append(x)
    return np.array(out, np.uint8).reshape(-1, n)


# ---------- linear staircase on words 0,1,2 (as stage_solver.py) ----------
def stage_linear(prev, w):
    tgt = T[OUTS[w]].reshape(-1).astype(np.uint8)
    n0 = max(1, int(np.ceil((5 * NL * NH - 5 * len(prev)) / 150)))
    for n in range(n0, 70):
        cols = []
        for (_, Mj) in prev:
            for o in range(5):
                c = np.zeros((5, NL, NH), np.uint8); c[o] = Mj; cols.append(c.reshape(-1))
        newp = []
        for j in range(n):
            e = rng.integers(0, 2, 5).astype(np.uint8)
            while not e.any():
                e = rng.integers(0, 2, 5).astype(np.uint8)
            y1 = rng.integers(0, 2, NL).astype(np.uint8); y2 = rng.integers(0, 2, NL).astype(np.uint8)
            newp.append((e, y1, y2))
            for y in (y1, y2):
                for h in range(NH):
                    c = np.zeros((5, NL, NH), np.uint8); c[:, :, h] = np.outer(e, y); cols.append(c.reshape(-1))
        A = np.array(cols, np.uint8).T
        m, nn = A.shape
        R = pack(np.concatenate([A, tgt[:, None]], axis=1))
        rk = eliminate(R, nn)
        wd, bt = nn // 64, np.uint64(nn % 64)
        rhs = ((R[:, wd] >> bt) & np.uint64(1)).astype(np.uint8)
        if rhs[rk:].any():
            continue
        # back-substitute: rows are reduced echelon (eliminate clears above too)
        x = np.zeros(nn, np.uint8)
        for i in range(rk):
            row = R[i]
            # pivot = lowest set coefficient bit
            for c in range(nn):
                if (row[c // 64] >> np.uint64(c % 64)) & np.uint64(1):
                    x[c] = rhs[i]
                    break
        off = 5 * len(prev)
        for j, (fo, Mj) in enumerate(prev):
            fo[w] = x[5 * j:5 * j + 5]
        for j, (e, y1, y2) in enumerate(newp):
            a1 = x[off + 2 * j * NH: off + (2 * j + 1) * NH]; a2 = x[off + (2 * j + 1) * NH: off + (2 * j + 2) * NH]
            prev.append(({w: e}, (np.outer(y1, a1) ^ np.outer(y2, a2)).astype(np.uint8)))
        return n
    raise RuntimeError('stage failed')


t0 = time.time()
prev = []
sizes = [stage_linear(prev, w) for w in (0, 1, 2)]
print('linear staircase words 0-2:', sizes, 'total', sum(sizes), f'{time.time() - t0:.0f}s', flush=True)
NP = len(prev)
Mst = np.array([Mj for _, Mj in prev], np.uint8)          # NP x NL x NH
T34 = T[OUTS[3] + OUTS[4]]                                 # 10 x NL x NH


def score(E, Y1, Y2, full=False):
    """number of Lambda functionals satisfiable together (greedy prefix in a fixed basis order)."""
    Kv = []
    for j in range(NNEW):
        Kv.append(np.outer(E[j], Y1[j]).reshape(-1)); Kv.append(np.outer(E[j], Y2[j]).reshape(-1))
    Kmat = np.array(Kv, np.uint8)                          # 2n x 130
    Lam = nullspace_rows(Kmat)                             # q x 130 : phi with phi . k = 0
    q = Lam.shape[0]
    Phi = Lam.reshape(q, 10, NL)
    coef = np.einsum('qol,jlh->qhjo', Phi, Mst) % 2         # q x 75 x NP x 10
    rhs = np.einsum('qol,olh->qh', Phi, T34) % 2
    A = coef.reshape(q * NH, NP * 10).astype(np.uint8)
    b = rhs.reshape(-1).astype(np.uint8)
    # greedy prefix: add functionals one by one
    ok = 0
    lo, hi = 0, q
    # binary search on prefix length (consistency is monotone in prefix)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if solve(A[:mid * NH], b[:mid * NH]):
            lo = mid
        else:
            hi = mid - 1
    return lo, q


def rnd_nz(k):
    v = rng.integers(0, 2, k).astype(np.uint8)
    while not v.any():
        v = rng.integers(0, 2, k).astype(np.uint8)
    return v


E = np.array([rnd_nz(10) for _ in range(NNEW)]); Y1 = np.array([rnd_nz(NL) for _ in range(NNEW)])
Y2 = np.array([rnd_nz(NL) for _ in range(NNEW)])
s, q = score(E, Y1, Y2)
print(f'n={NNEW} q={q} eq={75 * q} beta unknowns={NP * 10}; start score {s}/{q}', flush=True)
it = 0
while time.time() - t0 < TLIM and s < q:
    it += 1
    j = rng.integers(NNEW); which = rng.integers(3)
    E2, Y12, Y22 = E.copy(), Y1.copy(), Y2.copy()
    if which == 0:
        E2[j, rng.integers(10)] ^= 1
        if not E2[j].any(): continue
    elif which == 1:
        Y12[j, rng.integers(NL)] ^= 1
        if not Y12[j].any(): continue
    else:
        Y22[j, rng.integers(NL)] ^= 1
        if not Y22[j].any(): continue
    s2, q2 = score(E2, Y12, Y22)
    if q2 != q:
        continue
    if s2 >= s:
        if s2 > s:
            print(f'  it {it}: score {s2}/{q}  {time.time() - t0:.0f}s', flush=True)
        E, Y1, Y2, s = E2, Y12, Y22, s2
print(f'RESULT k={K} n={NNEW}: score {s}/{q} after {it} moves, {time.time() - t0:.0f}s', flush=True)
