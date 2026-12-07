import numpy as np, sys
NQ, W = 900, 32
lam = np.load('q631_lam.npy'); pairs = np.load('q631_pairs.npy')
d = np.fromfile(sys.argv[1], dtype=np.uint64).reshape(-1, 1 + NQ * W); T = d[:, 0]; S = d[:, 1:].reshape(-1, NQ, W)
bits = lambda M: np.unpackbits(M.view(np.uint8), axis=-1, bitorder='little').astype(np.uint8)
X0 = bits(S[0]); ns = X0.shape[1]; A0 = np.vstack([np.ones((1, ns), np.uint8), X0])
ev = lambda vec: ((vec.astype(np.int64) @ A0.astype(np.int64)) & 1).astype(np.uint8)
quad = np.zeros(ns, np.uint8)
for u, w in pairs: quad ^= ev(u) & ev(w)
for i in range(1, len(T)):
    X = bits(S[i]); res = (X[631] ^ quad).astype(bool)
    M = np.vstack([np.ones((1, ns), bool)] + [X[q][None].astype(bool) for q in range(NQ) if q != 631])
    C = np.vstack([res, ev(lam).astype(bool)]); r = 0
    for c in range(ns):
        rows = np.flatnonzero(M[r:, c]) + r
        if len(rows) == 0: continue
        p = rows[0]; M[[r, p]] = M[[p, r]]
        o = np.flatnonzero(M[:, c]); o = o[o != r]; M[o] ^= M[r]
        cr = np.flatnonzero(C[:, c]); C[cr] ^= M[r]; r += 1
        if r == M.shape[0]: break
    print(T[i], 'residual(cur q631 - quad) in span:', not C[0].any(), ' lambda in span:', not C[1].any(), flush=True)
