"""Staged (word-staircase) linear solve of a wired loader's mixed tensor, validation version.

Model (pivot basis, pure parts removed): T[o, l, h], o = 25 outputs (bits 1..5 of 5 words), l = 13 low coords
(rows l=7,14 dropped: handled by the mixed cache items in maoxin's design), h = 75 high coords.
A product j = fanout_j (25 bits) (x) (y1_j (x) A1_j + y2_j (x) A2_j).
Stage w (word order given): unknowns = fan-out bits on word w of all earlier products (5 each) + high factors A1, A2
of the n_w new products (whose fan-out on word w and low vectors y are fixed, random). Solved by GF(2) elimination.
Usage: python stage_solver.py K [seed] [order e.g. 01234]
"""
import sys
import time
import numpy as np
from tensor import mixed

K = int(sys.argv[1])
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ORDER = [int(c) for c in (sys.argv[3] if len(sys.argv) > 3 else '01234')]
rng = np.random.default_rng(SEED)
LOWKEEP = [i for i in range(15) if i + 1 not in (7, 14)]     # pivot low coord i <-> l = i+1
T35 = mixed(K)                                                  # 35 x 15 x 75
T = T35[:, LOWKEEP, :]
NL, NH = len(LOWKEEP), 75
OUTS = {w: [w * 7 + b for b in range(1, 6)] for w in range(5)}


def solve_gf2(A, b):
    """Solve A x = b over GF(2) (A: m x n uint8). Returns x or None."""
    m, n = A.shape
    M = np.concatenate([A, b[:, None]], axis=1).astype(np.uint8)
    W = (n + 1 + 63) // 64
    P = np.zeros((m, W * 64), np.uint8)
    P[:, :n + 1] = M
    R = np.packbits(P.reshape(m, W, 64)[:, :, ::-1], axis=2, bitorder='big').view('>u8').reshape(m, W).astype(np.uint64)
    # bit c of row is at word c//64, bit (c%64)
    piv_cols = []
    r = 0
    for c in range(n):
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
        piv_cols.append(c)
        r += 1
        if r == m:
            break
    wd, bt = n // 64, np.uint64(n % 64)
    rhs = ((R[:, wd] >> bt) & np.uint64(1)).astype(np.uint8)
    if rhs[r:].any():
        return None, int(rhs[r:].sum())
    x = np.zeros(n, np.uint8)
    for i, c in enumerate(piv_cols):
        x[c] = rhs[i]
    return x, 0


prev = []          # list of (fanout dict word->5 bits, M (NL x NH))
total = 0
t0 = time.time()
for si, w in enumerate(ORDER):
    tgt = T[OUTS[w]]                                            # 5 x NL x NH
    b = tgt.reshape(-1).astype(np.uint8)
    found = None
    n_lo = max(1, int(np.ceil((5 * NL * NH - 5 * len(prev)) / 150)) - 2)
    for n in range(n_lo, 60):
        cols = []
        # earlier products: beta_j (5 bits) -> column = e_o (x) M_j
        for (_, Mj) in prev:
            for o in range(5):
                c = np.zeros((5, NL, NH), np.uint8)
                c[o] = Mj
                cols.append(c.reshape(-1))
        newp = []
        for j in range(n):
            e = rng.integers(0, 2, 5).astype(np.uint8)
            while not e.any():
                e = rng.integers(0, 2, 5).astype(np.uint8)
            y1 = rng.integers(0, 2, NL).astype(np.uint8)
            y2 = rng.integers(0, 2, NL).astype(np.uint8)
            newp.append((e, y1, y2))
            for y in (y1, y2):
                for h in range(NH):
                    c = np.zeros((5, NL, NH), np.uint8)
                    c[:, :, h] = np.outer(e, y)
                    cols.append(c.reshape(-1))
        Amat = np.array(cols, np.uint8).T
        x, bad = solve_gf2(Amat, b)
        print(f'stage {si} word {w}: prev {len(prev)} new {n}: unknowns {Amat.shape[1]} eq {Amat.shape[0]} '
              f'{"OK" if x is not None else "inconsistent (%d)" % bad}  {time.time() - t0:.0f}s', flush=True)
        if x is not None:
            found = (n, x, newp)
            break
    n, x, newp = found
    off = 5 * len(prev)
    for j, (fo, Mj) in enumerate(prev):
        fo[w] = x[5 * j:5 * j + 5]
    for j, (e, y1, y2) in enumerate(newp):
        a1 = x[off + (2 * j) * NH: off + (2 * j + 1) * NH]
        a2 = x[off + (2 * j + 1) * NH: off + (2 * j + 2) * NH]
        Mj = (np.outer(y1, a1) ^ np.outer(y2, a2)).astype(np.uint8)
        prev.append(({w: e}, Mj))
    total += n
    print(f'  stage {si} done: {n} new products, total {total}', flush=True)
print('TOTAL products', total)
