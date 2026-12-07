"""Vectorized version of rowspan.py: per checkpoint, how many of each value's 48 factor rows are in the sampled span."""
import numpy as np, sys
NQ, W = 900, 32
d = np.fromfile('dump_fine.bin', dtype=np.uint64).reshape(-1, 1 + NQ * W)
T = d[:, 0].astype(np.int64); S = d[:, 1:].reshape(-1, NQ, W)
X0 = S[0]
raw = np.fromfile('rows_353.bin', dtype=np.uint8); pos = 0; vals = []
while pos < len(raw):
    w, nr = np.frombuffer(raw[pos:pos + 8], dtype=np.int32); pos += 8
    R = np.frombuffer(raw[pos:pos + nr * 120], dtype=np.uint64).reshape(nr, 15); pos += nr * 120; pos += 120
    vals.append((int(w), R))
def bits_of(M):  # (n, W) uint64 -> (n, W*64) bool
    return np.unpackbits(M.view(np.uint8), axis=1, bitorder='little').astype(bool)
X0b = bits_of(X0)
cand = []; owner = []
for vi, (w, R) in enumerate(vals):
    rb = np.unpackbits(R.view(np.uint8), axis=1, bitorder='little')[:, :901].astype(bool)
    v = (rb[:, 1:].astype(np.uint8) @ X0b.astype(np.uint8)) & 1
    v ^= rb[:, :1].astype(np.uint8)
    cand.append(v.astype(bool)); owner += [vi] * len(R)
C0 = np.vstack(cand); owner = np.array(owner)
def reduce_against(Mb, Cb):
    M = Mb.copy(); C = Cb.copy(); ncol = M.shape[1]; r = 0
    for col in range(ncol):
        if r >= M.shape[0]: break
        piv = np.flatnonzero(M[r:, col])
        if len(piv) == 0: continue
        p = r + piv[0]
        if p != r: M[[r, p]] = M[[p, r]]
        rows = np.flatnonzero(M[:, col]); rows = rows[rows != r]
        M[rows] ^= M[r]
        cr = np.flatnonzero(C[:, col]); C[cr] ^= M[r]
        r += 1
    return r, ~C.any(1)
step = int(sys.argv[1]) if len(sys.argv) > 1 else 1
start = int(sys.argv[2]) if len(sys.argv) > 2 else 1
for i in ([0] if step < 0 else range(start, len(T), step)):
    Mb = np.vstack([np.ones((1, W * 64), bool), bits_of(S[i])])
    rank, ok = reduce_against(Mb, C0)
    per = np.bincount(owner, weights=ok, minlength=len(vals)).astype(int)
    print(T[i], rank, 'full', int((per == 48).sum()), 'max', per.max(), ' '.join(map(str, per)), flush=True)
