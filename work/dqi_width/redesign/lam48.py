import numpy as np, sys
NQ, W = 900, 32
raw = np.fromfile('bm_48.bin', dtype=np.uint8); pos = 0; vals = []
ub = lambda b: np.unpackbits(np.frombuffer(b, dtype=np.uint8), bitorder='little')[:901].astype(np.uint8)
while pos < len(raw):
    w, nr = np.frombuffer(raw[pos:pos + 8], dtype=np.int32); pos += 8 + nr * 120
    lf = ub(raw[pos:pos + 120]); pos += 120
    Bm = np.unpackbits(np.frombuffer(raw[pos:pos + 901 * 120], dtype=np.uint8).reshape(901, 120), axis=1, bitorder='little')[:, :901].astype(np.uint8); pos += 901 * 120
    B = Bm.copy(); lam = lf.copy(); pairs = []
    while B.any():
        i, j = map(int, np.argwhere(B)[0]); u = B[j].copy(); u[i] = 1; u[j] = 0; v = B[i].copy(); v[j] = 1; v[i] = 0
        BP = (np.outer(u, v) ^ np.outer(v, u)) & 1; np.fill_diagonal(BP, 0); B ^= BP; lam ^= (u & v); pairs.append((u, v))
    vals.append((int(w), lam, pairs))
d = np.fromfile(sys.argv[1], dtype=np.uint64).reshape(-1, 1 + NQ * W); T = d[:, 0]; S = d[:, 1:].reshape(-1, NQ, W)
bits = lambda M: np.unpackbits(M.view(np.uint8), axis=-1, bitorder='little').astype(np.uint8)
X0 = bits(S[0]); ns = X0.shape[1]; A0 = np.vstack([np.ones((1, ns), np.uint8), X0]).astype(np.int64)
L = np.array([lam for _, lam, _ in vals]).astype(np.int64); LV = ((L @ A0) & 1).astype(bool)
for i in range(1, len(T), int(sys.argv[2]) if len(sys.argv) > 2 else 1):
    X = bits(S[i]).astype(bool)
    M = np.vstack([np.ones((1, ns), bool), X]); C = LV.copy(); r = 0
    for c in range(ns):
        rows = np.flatnonzero(M[r:, c]) + r
        if len(rows) == 0: continue
        p = rows[0]; M[[r, p]] = M[[p, r]]
        o = np.flatnonzero(M[:, c]); o = o[o != r]; M[o] ^= M[r]
        cr = np.flatnonzero(C[:, c]); C[cr] ^= M[r]; r += 1
        if r == M.shape[0]: break
    ok = ~C.any(1)
    print(T[i], 'lambda in span (incl. own wire) for', int(ok.sum()), 'of', len(vals), [vals[j][0] for j in np.flatnonzero(ok)][:12], flush=True)
