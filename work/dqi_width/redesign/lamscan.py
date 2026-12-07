import numpy as np, sys
exec(open('q631_derive.py').read().split("d = np.fromfile")[0])
np.save('q631_lam.npy', lam); np.save('q631_pairs.npy', np.array(pairs))
NQ, W = 900, 32
def scan(fn):
    d = np.fromfile(fn, dtype=np.uint64).reshape(-1, 1 + NQ * W); T = d[:, 0]; S = d[:, 1:].reshape(-1, NQ, W)
    bits = lambda M: np.unpackbits(M.view(np.uint8), axis=-1, bitorder='little').astype(np.uint8)
    X0 = bits(S[0]); ns = X0.shape[1]; A0 = np.vstack([np.ones((1, ns), np.uint8), X0])
    ev = lambda vec: ((vec.astype(np.int64) @ A0.astype(np.int64)) & 1).astype(bool)
    tg = np.array([ev(lam)] + [ev(x) for p in pairs for x in p])
    for i in range(1, len(T)):
        M = np.vstack([np.ones((1, ns), bool)] + [bits(S[i])[q][None].astype(bool) for q in range(NQ) if q != 631])
        C = tg.copy(); r = 0
        for c in range(ns):
            rows = np.flatnonzero(M[r:, c]) + r
            if len(rows) == 0: continue
            p = rows[0]; M[[r, p]] = M[[p, r]]
            o = np.flatnonzero(M[:, c]); o = o[o != r]; M[o] ^= M[r]
            cr = np.flatnonzero(C[:, c]); C[cr] ^= M[r]; r += 1
            if r == M.shape[0]: break
        ok = ~C.any(1)
        if ok[1:].all() or ok[0]: print(fn, T[i], 'lambda', ok[0], 'factors', ok[1:].sum(), flush=True)
scan(sys.argv[1])
