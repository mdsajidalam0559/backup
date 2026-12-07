import numpy as np, sys
def load(fn, nt):
    d = np.fromfile(fn, dtype=np.uint64).reshape(nt, 900, 32)
    return np.unpackbits(d.view(np.uint8).reshape(nt, 900, 256), axis=2, bitorder='little').astype(np.uint8)
def in_affine_span(states, t=0):
    # states: (900, 2048) ; test target column t against affine span of others
    X = np.concatenate([states, np.ones((1, states.shape[1]), np.uint8)], 0).T  # (2048, 901)
    others = np.delete(X, t, axis=0).astype(bool); tgt = X[t].astype(bool).copy()
    # row reduce others (Gaussian elimination over GF(2)) on columns
    A = others.copy(); piv_rows = []; r = 0; cols = A.shape[1]; pivcols = []
    for c in range(cols):
        rows = np.flatnonzero(A[r:, c]) + r if r < A.shape[0] else []
        if len(rows) == 0: continue
        p = rows[0]; A[[r, p]] = A[[p, r]]
        mask = A[:, c].copy(); mask[r] = False; A[mask] ^= A[r]
        pivcols.append(c); r += 1
        if r == A.shape[0]: break
    for i, c in enumerate(pivcols):
        if tgt[c]: tgt ^= A[i]
    return not tgt.any(), r
if __name__ == '__main__':
    fn = sys.argv[1]; Ts = sys.argv[2:]
    S = load(fn, len(Ts))
    for i, T in enumerate(Ts):
        ok, rk = in_affine_span(S[i]); print(T, 'rank', rk, 'target in affine span of 2047 generic k=34 states:', ok, flush=True)
