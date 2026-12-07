import numpy as np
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
